//
//  ChatCancellationTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import lmd_model_host

final class ChatCancellationTests: XCTestCase {
  private final class Upstream: URLProtocol, @unchecked Sendable {
    // The test controls each URLProtocol only after startLoading has published its response.
    struct Transfer: @unchecked Sendable {
      let upstream: Upstream
    }

    static let started = AsyncStream<Transfer>.makeStream()
    let stopped = AsyncStream<Void>.makeStream()

    override static func canInit(with _: URLRequest) -> Bool { true }
    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
      if request.value(forHTTPHeaderField: "Accept") == "text/event-stream" {
        respond("data: {}\n\n", contentType: "text/event-stream")
      }
      Self.started.continuation.yield(Transfer(upstream: self))
    }

    override func stopLoading() {
      stopped.continuation.finish()
    }

    func succeed() {
      respond("{}", contentType: "application/json")
      client?.urlProtocolDidFinishLoading(self)
    }

    private func respond(_ text: String, contentType: String) {
      guard let url = request.url,
        let response = HTTPURLResponse(
          url: url, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": contentType])
      else {
        client?.urlProtocol(self, didFailWithError: URLError(.badURL))
        return
      }
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: Data(text.utf8))
    }
  }

  private struct Reply: Sendable {
    let id = UUID()
    let frames = AsyncStream<BackendFrame>.makeStream()
    let completions = AsyncStream<Void>.makeStream()

    func start(
      in registry: ChatRequestRegistry, host: ChatHost, stream: Bool
    ) throws -> Task<Void, Never> {
      let request = BackendRequest(
        requestID: id,
        kind: .chat,
        openAIBody: Data("{}".utf8),
        stream: stream,
        endpointPath: "/v1/chat/completions")
      return try XCTUnwrap(
        registry.start(
          request,
          host: host,
          send: { frames.continuation.yield($0) },
          complete: { completions.continuation.yield(()) }))
    }

    func verifyCompletion() async {
      completions.continuation.finish()
      var count = 0
      for await _ in completions.stream { count += 1 }
      expect(count) == 1
    }
  }

  func testCancelStopsOnlyTheSelectedURLSessionTransferAndCompletesEachRequestOnce() async throws {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [Upstream.self]
    let session = URLSession(configuration: configuration)
    defer { session.invalidateAndCancel() }
    let host = try ChatHost(
      modelPath: "tiny",
      binaryPath: "fixture",
      logPath: nil,
      contextLength: nil,
      chatOptions: nil,
      upstream: (port: 8_080, session: session))
    let registry = ChatRequestRegistry()
    var started = Upstream.started.stream.makeAsyncIterator()
    for stream in [true, false] {
      let pending = Reply()
      let canceled = try pending.start(in: registry, host: host, stream: stream)
      let first = await started.next()
      let paused = try XCTUnwrap(first).upstream
      var frames = pending.frames.stream.makeAsyncIterator()
      if stream {
        let header = await frames.next()
        let chunk = await frames.next()
        expect(header)
          == .responseStarted(
            requestID: pending.id, statusCode: 200, contentType: "text/event-stream")
        expect(chunk) == .chunk(requestID: pending.id, data: Data("data: {}\n\n".utf8))
      }
      let other = Reply()
      let active = try other.start(in: registry, host: host, stream: false)
      let second = await started.next()
      let surviving = try XCTUnwrap(second).upstream
      expect(registry.cancel(UUID())) == false
      expect(registry.cancel(pending.id)) == true
      await canceled.value
      var stopped = paused.stopped.stream.makeAsyncIterator()
      _ = await stopped.next()
      expect(active.isCancelled) == false
      surviving.succeed()
      await active.value
      pending.frames.continuation.finish()
      let terminal = await frames.next()
      expect(terminal) == .failed(requestID: pending.id, message: "Chat request canceled.")
      let extra = await frames.next()
      expect(extra) == nil
      other.frames.continuation.finish()
      var response: [BackendFrame] = []
      for await frame in other.frames.stream { response.append(frame) }
      expect(response) == [
        .responseStarted(requestID: other.id, statusCode: 200, contentType: "application/json"),
        .chunk(requestID: other.id, data: Data("{}".utf8)), .done(requestID: other.id),
      ]
      await pending.verifyCompletion()
      await other.verifyCompletion()
      expect(registry.cancel(pending.id)) == false
      expect(registry.cancel(other.id)) == false
    }
  }
}
