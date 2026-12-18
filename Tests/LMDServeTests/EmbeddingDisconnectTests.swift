//
//  EmbeddingDisconnectTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import BrokerConfigKeys
import Foundation
import Hummingbird
import Network
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime
import Synchronization
import XCTest

@testable import LMDServeSupport
@testable import lmd_serve

private let log = AppLogger.logger(category: "EmbeddingDisconnectTests")

final class EmbeddingDisconnectTests: XCTestCase {
  func testHTTPDisconnectCancelsPendingEmbeddingAndReleasesRouterSlot() async throws {
    let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let fixture = try makeBroker(at: root)
    let endpoint = try await startHTTP(state: fixture.state)
    let body = try JSONEncoder().encode(EmbeddingInput(model: fixture.host.modelID, input: "test"))
    let connection = NWConnection(host: "127.0.0.1", port: endpoint, using: .tcp)
    defer { connection.cancel() }
    connection.start(queue: DispatchQueue(label: "EmbeddingDisconnectTests"))
    try await send(body, to: connection, port: endpoint)

    let first = try await fixture.host.started.value()
    let pending = await fixture.state.router.snapshot()
    expect(pending.loaded.first?.inFlightRequests) == 1
    connection.cancel()
    let canceled = try await fixture.host.canceled.value()
    expect(canceled) == first

    try await verifyNextResponse(body, port: endpoint, vectors: fixture.host.vectors)
    let complete = await fixture.state.router.snapshot()
    expect(complete.loaded.first?.inFlightRequests) == 0
    expect(fixture.host.submissions.withLock { $0.count }) == 2
  }

  private struct EmbeddingInput: Encodable {
    let model: String
    let input: String
  }

  private struct Embeddings: Decodable {
    struct Row: Decodable {
      let embedding: [Float]
    }

    let data: [Row]
  }

  private func makeBroker(at root: URL) throws -> (state: BrokerState, host: PendingEmbeddingHost) {
    let directory = root.appending(component: "embedding")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    try Data("{}".utf8).write(to: directory.appending(component: "config.json"))
    try Data("[]".utf8).write(to: directory.appending(component: "modules.json"))
    try Data([0]).write(to: directory.appending(component: "weights.bin"))
    let catalog = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
    let model = try XCTUnwrap(catalog.models.first)
    expect(model.kind) == .embedding
    let host = PendingEmbeddingHost(modelID: model.id, sizeBytes: model.sizeBytes)
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: Data(
        """
        {"model_type":"qwen2","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,
         "num_key_value_heads":1,"vocab_size":32,"intermediate_size":32,"dtype":"float16"}
        """.utf8),
      modelBytes: model.sizeBytes,
      contextLength: 32)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: { MemoryReading(availableBytes: .max, underPressure: false) },
      embeddingEstimate: { _, _ in estimate },
      spawner: { _, _, _ in host },
      requestWaitTimeoutMillis: 1_000)
    let environment = defaultBrokerEnvironment(overrides: [.dataDir: root.path])
    let config = try BrokerConfig(source: EnvironmentConfigSource(environment: environment))
    let state = try BrokerState(
      catalog: catalog,
      router: router,
      config: config,
      aliasStore: LoadedAliasStore(),
      pendingSpawns: PendingSpawns(),
      hostServers: HostServerStore())
    return (state, host)
  }

  private func startHTTP(state: BrokerState) async throws -> NWEndpoint.Port {
    let listening = Signal<Int>("The embedding test server bound its socket.")
    let router = Router()
    registerRoutes(on: router, state: state)
    let app = Application(
      router: router,
      configuration: .init(address: .hostname("127.0.0.1", port: 0))
    ) { channel in
      guard let port = channel.localAddress?.port else {
        log.error("http.fixture_address_missing")
        return
      }
      listening.record(port)
    }
    let service = Task { try await app.run() }
    addTeardownBlock {
      service.cancel()
      if case .failure(let error) = await service.result, !(error is CancellationError) {
        throw error
      }
    }
    let number = try await listening.value()
    return try XCTUnwrap(NWEndpoint.Port(rawValue: try XCTUnwrap(UInt16(exactly: number))))
  }

  private func send(_ body: Data, to connection: NWConnection, port: NWEndpoint.Port) async throws {
    let header = [
      "POST /v1/embeddings HTTP/1.1",
      "Host: 127.0.0.1:\(port.rawValue)",
      "Content-Type: application/json",
      "Content-Length: \(body.count)",
      "",
      "",
    ].joined(separator: "\r\n")
    let written = Signal<Result<Void, NWError>>("The first embedding request was sent.")
    connection.send(
      content: Data(header.utf8) + body,
      completion: .contentProcessed { error in
        written.record(error.map { .failure($0) } ?? .success(()))
      })
    try await written.value().get()
  }

  private func verifyNextResponse(_ body: Data, port: NWEndpoint.Port, vectors: [[Float]])
    async throws
  {
    let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port.rawValue)/v1/embeddings"))
    var request = URLRequest(url: url)
    request.httpMethod = "POST"
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    request.httpBody = body
    let configuration = URLSessionConfiguration.ephemeral
    configuration.timeoutIntervalForRequest = 5
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }
    let (data, response) = try await session.data(for: request)
    let http = try XCTUnwrap(response as? HTTPURLResponse)
    expect(http.statusCode) == 200
    guard http.statusCode == 200 else {
      let bodyText = String(bytes: data, encoding: .utf8) ?? "Invalid UTF-8"
      log.error("http.fixture_response_failed body=\(bodyText, privacy: .private)")
      return
    }
    let embeddings = try JSONDecoder().decode(Embeddings.self, from: data)
    expect(embeddings.data.map(\.embedding)) == vectors
  }
}

// MARK: - Signal

private final class Signal<Value: Sendable>: Sendable {
  private let received = Mutex<Value?>(nil)
  private let expectation: XCTestExpectation

  init(_ description: String) {
    expectation = XCTestExpectation(description: description)
  }

  func record(_ result: Value) {
    received.withLock { $0 = result }
    expectation.fulfill()
  }

  func value() async throws -> Value {
    let timeoutSeconds: TimeInterval = 5
    let result = await XCTWaiter.fulfillment(of: [expectation], timeout: timeoutSeconds)
    return try XCTUnwrap(
      result == .completed ? received.withLock { $0 } : nil, expectation.expectationDescription)
  }
}

// MARK: - PendingEmbeddingHost

private final class PendingEmbeddingHost: ModelServer, Sendable {
  let modelID: String
  let sizeBytes: Int64
  let submissions = Mutex<[UUID]>([])
  let started = Signal<UUID>("The first embedding response is awaiting its terminal frame.")
  let canceled = Signal<UUID>("The broker canceled the first embedding response reader.")
  let vectors: [[Float]]

  init(modelID: String, sizeBytes: Int64) {
    self.modelID = modelID
    self.sizeBytes = sizeBytes
    let firstComponent: Float = 0.25
    let secondComponent: Float = 0.75
    vectors = [[firstComponent, secondComponent]]
  }

  func spawn() {
    // The fixture host runs in the test process.
  }

  func waitReady() {
    // The fixture can accept requests immediately.
  }

  func stats() -> BackendStats { BackendStats(rssBytes: 0, gpuActiveBytes: 0, gpuCacheBytes: 0) }

  func shutdown() {
    // The request stream ends through cancellation or its terminal frame.
  }

  func send(_ request: BackendRequest) -> AsyncThrowingStream<BackendFrame, Error> {
    let id = request.requestID
    let first = submissions.withLock { ids in
      ids.append(id)
      return ids.count == 1
    }
    return AsyncThrowingStream { continuation in
      let encoded = VectorBlob.encode(vectors)
      continuation.yield(.vectors(requestID: id, dims: encoded.dims, payload: encoded.payload))
      continuation.yield(.usage(requestID: id, promptTokens: 1, completionTokens: 0))
      if first {
        continuation.onTermination = { [canceled] reason in
          if case .cancelled = reason { canceled.record(id) }
        }
        started.record(id)
      } else {
        continuation.yield(.done(requestID: id))
        continuation.finish()
      }
    }
  }
}
