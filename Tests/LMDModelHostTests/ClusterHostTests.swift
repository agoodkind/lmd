//
//  ClusterHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import Synchronization
import XCTest

@testable import lmd_model_host

final class ClusterHostTests: XCTestCase {
  private final class Connection: ClusterConnection {
    static let reply = Data(#"[{"generatedTokens":[4]}, {"generatedTokens":[2,3]}]"#.utf8)
    let waitForReply: Bool
    let requests = AsyncStream<Data>.makeStream()
    let replies = AsyncStream<Data>.makeStream()
    let closed = Mutex(false)
    let invalidated = Mutex(false)
    let received = Mutex<[Data]>([])
    let exitHandler = Mutex<(@Sendable () -> Void)?>(nil)

    init(waitForReply: Bool = false) {
      self.waitForReply = waitForReply
    }

    func start(onExit: @escaping @Sendable () -> Void) -> ClusterReady {
      exitHandler.withLock { $0 = onExit }
      return ClusterReady(contextLength: 6, vocabularySize: 16, workerPIDs: [12, 13])
    }

    func exchange(_ line: Data) async throws -> Data {
      received.withLock { $0.append(line) }
      requests.continuation.yield(line)
      guard waitForReply else { return Self.reply }
      var reader = replies.stream.makeAsyncIterator()
      guard let value = await reader.next() else { throw CocoaError(.fileReadUnknown) }
      return value
    }

    func residentBytes() -> Int64 { 100 }

    func shutdown() {
      closed.withLock { $0 = true }
      replies.continuation.finish()
      requests.continuation.finish()
      let notify = exitHandler.withLock { handler in
        defer { handler = nil }
        return handler
      }
      notify?()
    }

    func host(stop: [Int32] = []) -> ClusterHost {
      ClusterHost(
        coordinator: self,
        options: .init(plan: Data("{}".utf8), maxTokens: 3, stopToken: stop),
        contextLength: 4
      ) { [self] in
        invalidated.withLock { $0 = true }
      }
    }
  }

  private func request(_ prompts: [[Int32]]?, cache: PromptCacheAction? = nil) -> BackendRequest {
    BackendRequest(
      requestID: UUID(),
      kind: .chat,
      openAIBody: Data(),
      stream: false,
      cacheAction: cache,
      clusterPrompts: prompts)
  }

  private func submit(_ request: BackendRequest, to host: any ChatRequestHost) async
    -> [BackendFrame]
  {
    let frames = AsyncStream<BackendFrame>.makeStream()
    await host.serve(request) { frames.continuation.yield($0) }
    frames.continuation.finish()
    var values: [BackendFrame] = []
    for await frame in frames.stream { values.append(frame) }
    return values
  }

  func testCoordinatorArgumentsKeepPlanAndContextSeparateFromTokenBatches() {
    let options = ClusterLoadOptions(
      plan: Data("{}".utf8),
      cpu: true,
      ssh: ["peer"],
      sshConfig: "/etc/ssh/config",
      sshExecutable: "/bin/lmd",
      peerModel: ["peer=/Models/Other"],
      maxTokens: 3,
      stopToken: [4, 6])
    let coordinator = ClusterCoordinator(model: "/Models/Tiny", options: options, contextLength: 8)
    let plan = URL(fileURLWithPath: "/plan.json")
    expect(coordinator.arguments(plan: plan)) == [
      "cluster", "infer", plan.path, "--model", "/Models/Tiny", "--batch", "--cluster-host",
      "--max-tokens", "3", "--cluster-context-length", "8", "--cpu", "--ssh", "peer",
      "--ssh-config", "/etc/ssh/config", "--ssh-executable", "/bin/lmd",
      "--peer-model", "peer=/Models/Other", "--stop-token", "4", "--stop-token", "6",
    ]
  }

  func testInvalidRequestsLeaveTheReadyCoordinatorAvailableForLaterBatches() async throws {
    let connection = Connection()
    let host = connection.host()
    try await host.load()
    let stats = await host.stats()
    expect(stats?.rssBytes) == 100
    for invalid in [
      request(nil), request([]), request([[]]), request([[-1]]), request([[16]]),
      request([[1, 2, 3, 4, 5]]), request([[1]], cache: .clear),
    ] {
      let frames = await submit(invalid, to: host)
      guard case .failed(let id, _) = frames.first else {
        fail("Expected rejection.")
        return
      }
      expect(id) == invalid.requestID
      expect(frames.count) == 1
    }
    expect(connection.received.withLock { $0.isEmpty }) == true
    for _ in 0..<2 {
      let valid = request([[0, 1, 2, 3], [15]])
      let data = Connection.reply
      let frames = await submit(valid, to: host)
      expect(frames) == [
        .chunk(requestID: valid.requestID, data: data), .done(requestID: valid.requestID),
      ]
    }
    let lines = connection.received.withLock { $0 }
    expect(lines) == Array(repeating: Data("[[0,1,2,3],[15]]\n".utf8), count: 2)
    await host.shutdown()
    expect(connection.closed.withLock { $0 }) == true
    expect(connection.invalidated.withLock { $0 }) == false
  }

  func testCancellationClosesTheChannelBeforeItCanServeAnotherRequest() async throws {
    let connection = Connection(waitForReply: true)
    let host = connection.host()
    try await host.load()
    let registry = ChatRequestRegistry()
    let query = request([[1]])
    let events = AsyncStream<BackendFrame>.makeStream()
    let task = try XCTUnwrap(
      registry.start(
        query,
        host: host,
        send: { events.continuation.yield($0) },
        complete: {
          connection.requests.continuation.finish()
          events.continuation.finish()
        }))
    var sent = connection.requests.stream.makeAsyncIterator()
    let pending = await sent.next()
    expect(pending) != nil
    expect(registry.cancel(query.requestID)) == true
    await task.value
    var frames: [BackendFrame] = []
    for await frame in events.stream { frames.append(frame) }
    expect(frames) == [.failed(requestID: query.requestID, message: "Cluster request canceled.")]
    expect(connection.closed.withLock { $0 }) == true
    expect(connection.invalidated.withLock { $0 }) == true
    _ = await submit(request([[2]]), to: host)
    expect(connection.received.withLock { $0.count }) == 1
  }

  func testCoordinatorFailureInvalidatesTheHostAndDoesNotForwardPartialData() async throws {
    let connection = Connection(waitForReply: true)
    let host = connection.host()
    try await host.load()
    connection.replies.continuation.finish()
    let query = request([[1]])
    let frames = await submit(query, to: host)
    expect(frames) == [.failed(requestID: query.requestID, message: "Cluster inference failed.")]
    expect(connection.closed.withLock { $0 }) == true
    expect(connection.invalidated.withLock { $0 }) == true
  }

  func testReadinessDeadlineRejectsAnIdleCoordinator() throws {
    let input = Pipe()
    let output = Pipe()
    let channel = ClusterPipe(
      input: input.fileHandleForReading, output: output.fileHandleForWriting)
    defer { channel.close() }
    try channel.configure()
    expect(try channel.readLine(deadline: ContinuousClock.now)).to(throwError())
  }

  func testReadinessDeadlineRejectsAReplyThatBecomesReadableTooLate() throws {
    let deadline = ContinuousClock.now
    let earlier = deadline.advanced(by: .seconds(-1))
    let input = Pipe()
    let output = Pipe()
    let reads = Mutex(0)
    let now: @Sendable () -> ContinuousClock.Instant = {
      reads.withLock { count in
        count += 1
        return count == 1 ? earlier : deadline
      }
    }
    let channel = ClusterPipe(
      input: input.fileHandleForReading, output: output.fileHandleForWriting, now: now)
    defer { channel.close() }
    try channel.configure()
    try input.fileHandleForWriting.write(contentsOf: Data("{}\n".utf8))
    expect(try channel.readLine(deadline: deadline)).to(
      throwError { (error: ClusterHostError) in
        expect(error.errorDescription) == "Cluster workers did not become ready in time."
      })
  }

  func testReadinessRejectsInvalidStopTokensAndClosesTheCoordinator() async throws {
    let connection = Connection()
    let host = connection.host(stop: [16])
    do {
      try await host.load()
      fail("The stop token must fit the reported vocabulary.")
    } catch {
      guard error is ClusterHostError else { throw error }
      expect(connection.closed.withLock { $0 }) == true
    }
  }

  func testOrdinaryChatHostRejectsClusterPrompts() async throws {
    let host = try ChatHost(
      modelPath: "tiny",
      binaryPath: "unused",
      logPath: nil,
      contextLength: nil,
      chatOptions: nil)
    let query = request([[1]])
    let frames = await submit(query, to: host)
    expect(frames)
      == [.failed(requestID: query.requestID, message: "Load a cluster to submit token batches.")]
  }
}
