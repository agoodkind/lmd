import Foundation
import Hummingbird
import HummingbirdTesting
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMRuntime
import XCTest

@testable import LMDServeSupport
@testable import lmd_serve

private final class FakeModelServer: ModelServer, @unchecked Sendable {
  let modelID: String
  let sizeBytes: Int64
  var isRunning = true

  private let framesFor: @Sendable (BackendRequest) -> [BackendFrame]
  private let lock = NSLock()
  private var request: BackendRequest?

  var lastRequest: BackendRequest? {
    lock.lock()
    defer { lock.unlock() }
    return request
  }

  init(
    modelID: String,
    sizeBytes: Int64,
    framesFor: @escaping @Sendable (BackendRequest) -> [BackendFrame]
  ) {
    self.modelID = modelID
    self.sizeBytes = sizeBytes
    self.framesFor = framesFor
  }

  func spawn() {}
  func waitReady() {}

  func send(_ request: BackendRequest) -> AsyncThrowingStream<BackendFrame, Error> {
    lock.lock()
    self.request = request
    lock.unlock()
    let frames = framesFor(request)
    return AsyncThrowingStream { continuation in
      for frame in frames {
        continuation.yield(frame)
      }
      continuation.finish()
    }
  }

  func stats() -> BackendStats {
    BackendStats(rssBytes: 0, gpuActiveBytes: 0, gpuCacheBytes: 0)
  }

  func shutdown() {
    isRunning = false
  }
}

final class ModelServerRequestsTests: XCTestCase {
  func testBrokerRoutesAndTelemetry() async throws {
    SwiftLMMetrics.bootstrap(process: "lmd-serve", sourceID: "broker")
    let video = videoModel()
    let embedding = ModelDescriptor(
      id: "nv", displayName: "nv", path: "/nv", sizeBytes: 42, kind: .embedding)
    let encoded = try await VideoFrameCodec.encode(
      result: .buffered(
        statusCode: 200, contentType: "application/json",
        body: Data(#"{"object":"chat.completion"}"#.utf8)), requestID: UUID())
    let videoServer = FakeModelServer(modelID: video.id, sizeBytes: video.sizeBytes) { request in
      encoded.map { rekey($0, to: request.requestID) }
    }
    let embedServer = FakeModelServer(modelID: embedding.id, sizeBytes: embedding.sizeBytes) {
      request in
      let (dims, payload) = VectorBlob.encode([[1, 0]])
      return [
        .vectors(requestID: request.requestID, dims: dims, payload: payload),
        .usage(requestID: request.requestID, promptTokens: 1, completionTokens: 0),
        .done(requestID: request.requestID),
      ]
    }
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: { MemoryReading(availableBytes: 1_000_000, underPressure: false) },
      spawner: { model, _, _ in model.kind == .video ? videoServer : embedServer })
    let config = try loadBrokerConfig(from: Data("[broker]\nprometheus_metrics = true".utf8))
    let state = BrokerState(
      catalog: ModelCatalog(roots: []), router: router, config: config, models: [video, embedding],
      aliasStore: LoadedAliasStore(), pendingSpawns: PendingSpawns(), hostServers: HostServerStore()
    )
    let routes = Router<BasicRequestContext>()
    registerRoutes(on: routes, state: state)
    let clip = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString + ".mov")
    try Data([1]).write(to: clip)
    defer { try? FileManager.default.removeItem(at: clip) }
    let path = "/v1/chat/completions"
    let body = """
      {"model":"Video","messages":[{"role":"user","content":[
        {"type":"video_url","video_url":{"url":"\(clip.absoluteString)","fps":16}}]}]}
      """
    try await Application(router: routes).test(.router) { client in
      try await client.execute(
        uri: path, method: .post, body: ByteBuffer(string: #"{"model":"text","messages":[]}"#)
      ) { response in
        expect(response.status) == .badRequest
        expect(String(buffer: response.body).contains("video chat completions only")) == true
      }
      try await client.execute(uri: path, method: .post, body: ByteBuffer(string: body)) {
        response in
        expect(response.status) == .ok
        expect(videoServer.lastRequest?.kind) == .video
      }
      try await client.execute(
        uri: "/v1/embeddings", method: .post,
        body: ByteBuffer(string: #"{"model":"nv","input":"sample"}"#)
      ) { response in
        expect(response.status) == .ok
        expect(embedServer.lastRequest?.kind) == .embedding
        expect(String(buffer: response.body).contains("embedding")) == true
      }
      try await client.execute(uri: "/metrics", method: .get) { response in
        let metrics = String(buffer: response.body).split(separator: "\n")
        let loaded = try XCTUnwrap(metrics.first { $0.hasPrefix("lmd_broker_loaded_models{") })
        expect(loaded.split(separator: " ").last.flatMap { Double($0) }) == 2
      }
      try await client.execute(uri: "/swiftlmd/traces", method: .get) { response in
        let traces = String(buffer: response.body)
        expect(traces.contains("embedding")) == true
        expect(traces.contains("video")) == true
      }
    }
  }

  func testEmbeddingRequestRoundTripsVectorsAndUsageTokens() async throws {
    let expected: [[Float]] = [[1, 2, 3], [-1, 0.5, 4]]
    let server = FakeModelServer(modelID: "/m", sizeBytes: 42) { request in
      let (dims, payload) = VectorBlob.encode(expected)
      return [
        .vectors(requestID: request.requestID, dims: dims, payload: payload),
        .usage(requestID: request.requestID, promptTokens: 7, completionTokens: 0),
        .done(requestID: request.requestID),
      ]
    }

    let result = try await embedWithModelServer(
      server: server,
      inputs: ["a", "b"],
      requestID: UUID()
    )

    expect(result.vectors) == expected
    expect(result.promptTokens) == 7
    expect(server.lastRequest?.kind) == .embedding
    expect(server.lastRequest?.stream ?? true) == false
  }

  func testEmbeddingThrowsOnFailedFrame() async {
    let server = FakeModelServer(modelID: "/m", sizeBytes: 0) { request in
      [.failed(requestID: request.requestID, message: "boom")]
    }

    do {
      _ = try await embedWithModelServer(server: server, inputs: ["a"], requestID: UUID())
      fail("expected host failure")
    } catch let error as ModelServerEmbeddingError {
      expect(error) == .hostFailed(message: "boom")
    } catch {
      fail("expected ModelServerEmbeddingError, got \(error)")
    }
  }

  func testBufferedVideoResponseReconstructsThroughCodec() async throws {
    let body = Data(#"{"object":"chat.completion"}"#.utf8)
    let model = videoModel()
    let encoded = try await VideoFrameCodec.encode(
      result: .buffered(statusCode: 200, contentType: "application/json", body: body),
      requestID: UUID()
    )
    let server = FakeModelServer(modelID: model.id, sizeBytes: model.sizeBytes) { request in
      encoded.map { frame in rekey(frame, to: request.requestID) }
    }

    let result = try await completeVideoChatWithModelServer(
      server: server,
      request: routeRequest(model: model, wantsStream: false),
      requestID: UUID()
    )

    guard case .buffered(let statusCode, let contentType, let decodedBody) = result else {
      fail("expected buffered result")
      return
    }
    expect(statusCode) == 200
    expect(contentType) == "application/json"
    expect(decodedBody) == body
    expect(server.lastRequest?.kind) == .video
    expect(server.lastRequest?.stream ?? true) == false
  }

  func testStreamingVideoResponseForwardsBodyChunksAsRawBytes() async throws {
    let id = "chatcmpl-test"
    let model = videoModel()
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
      continuation.yield(.role(id: id, created: 1, model: model.id, role: "assistant"))
      continuation.yield(.content(id: id, created: 1, model: model.id, content: "hi"))
      continuation.yield(
        .finish(id: id, created: 1, model: model.id, finishReason: "stop", usage: nil))
      continuation.finish()
    }
    let encoded = try await VideoFrameCodec.encode(
      result: .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: events,
        appendDoneFrame: true,
        lifetimeToken: nil
      ),
      requestID: UUID()
    )
    // The reference body is every chunk after the header: the verbatim SSE bytes
    // the host serialized, including the terminal [DONE] line.
    var expected = Data()
    for frame in encoded.dropFirst() {
      if case .chunk(_, let bytes) = frame {
        expected.append(bytes)
      }
    }
    let server = FakeModelServer(modelID: model.id, sizeBytes: model.sizeBytes) { request in
      encoded.map { frame in rekey(frame, to: request.requestID) }
    }

    let result = try await completeVideoChatWithModelServer(
      server: server,
      request: routeRequest(model: model, wantsStream: true),
      requestID: UUID()
    )

    guard case let .streaming(statusCode, contentType, rebuilt, appendDone, _) = result
    else {
      fail("expected streaming result")
      return
    }
    expect(statusCode) == 200
    expect(contentType) == "text/event-stream"
    // The host already serialized [DONE]; the broker must not re-append one.
    expect(appendDone) == false
    var assembled = Data()
    for try await event in rebuilt {
      guard case .rawBytes(let bytes) = event else {
        fail("expected rawBytes events")
        return
      }
      assembled.append(bytes)
    }
    expect(assembled) == expected
    expect(server.lastRequest?.kind) == .video
    expect(server.lastRequest?.stream ?? false) == true
  }

  func testVideoMissingSamplingFPSThrowsTypedError() async {
    let model = ModelDescriptor(
      id: "/models/video",
      displayName: "Video",
      path: "/models/video",
      kind: .video,
      capabilities: ModelCapabilities(video: true)
    )
    let server = FakeModelServer(modelID: model.id, sizeBytes: 0) { _ in [] }

    do {
      _ = try await completeVideoChatWithModelServer(
        server: server,
        request: routeRequest(model: model, wantsStream: false),
        requestID: UUID()
      )
      fail("expected missing videoSamplingFPS")
    } catch let error as VideoChatBackendError {
      expect(error) == .modelMissingVideoSamplingFPS(modelID: model.id)
    } catch {
      fail("expected VideoChatBackendError, got \(error)")
    }
  }

  func testEmbeddingMapsContextLengthFailureToTypedError() async {
    let message = EmbeddingErrorEnvelope.contextLengthMessage(
      limit: 4_096, tokenCount: 9_000, index: 0)
    let server = FakeModelServer(modelID: "/m", sizeBytes: 0) { request in
      [.failed(requestID: request.requestID, message: message)]
    }

    await expect {
      try await embedWithModelServer(server: server, inputs: ["a"], requestID: UUID())
    }.to(throwError(ModelServerEmbeddingError.contextLengthExceeded(message: message)))
  }
}

private func videoModel() -> ModelDescriptor {
  ModelDescriptor(
    id: "/models/video",
    displayName: "Video",
    path: "/models/video",
    sizeBytes: 42,
    kind: .video,
    capabilities: ModelCapabilities(video: true, videoSamplingFPS: 2)
  )
}

private func routeRequest(
  model: ModelDescriptor,
  wantsStream: Bool
) -> VideoChatRouteRequest {
  VideoChatRouteRequest(
    model: model,
    endpoint: .chatCompletions,
    bodyData: Data(#"{"model":"x","messages":[]}"#.utf8),
    wantsStream: wantsStream,
    videos: []
  )
}

private func rekey(_ frame: BackendFrame, to requestID: UUID) -> BackendFrame {
  switch frame {
  case .chunk(_, let data):
    return .chunk(requestID: requestID, data: data)
  case .vectors(_, let dims, let payload):
    return .vectors(requestID: requestID, dims: dims, payload: payload)
  case .usage(_, let promptTokens, let completionTokens):
    return .usage(
      requestID: requestID,
      promptTokens: promptTokens,
      completionTokens: completionTokens
    )
  case .done:
    return .done(requestID: requestID)
  case .failed(_, let message):
    return .failed(requestID: requestID, message: message)
  case .hello, .ready, .stats, .metricsSnapshot:
    return frame
  }
}
