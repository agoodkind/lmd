//
//  ClusterRepliesTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import Synchronization
import XCTest

@testable import SwiftLMControl

final class ClusterRepliesTests: XCTestCase {
  private struct Batch {
    let id: UUID
    let task: Task<Data, Error>
    let acknowledge: ClusterReplies.Acknowledgment
    let cancellations: Counter

    init(_ calls: ClusterReplies) async throws {
      let requestID = UUID()
      let sent = AsyncStream<ClusterReplies.Acknowledgment>.makeStream()
      let counter = Counter()
      id = requestID
      cancellations = counter
      task = Task {
        defer { sent.continuation.finish() }
        return try await calls.request(
          requestID,
          send: { sent.continuation.yield($0) },
          cancel: { counter.count.withLock { $0 += 1 } })
      }
      var reader = sent.stream.makeAsyncIterator()
      let callback = await reader.next()
      acknowledge = try XCTUnwrap(callback)
    }
  }

  private final class Counter: Sendable {
    let count = Mutex(0)
  }

  func testConcurrentRepliesUseRequestIdentityAndFinishOnce() async throws {
    let calls = ClusterReplies()
    let first = try await Batch(calls)
    let second = try await Batch(calls)
    let data = Data("[[1,2]]".utf8)
    first.acknowledge(.success(.ok))
    calls.deliver(.clusterJSON(UUID(), Data()))
    calls.deliver(.clusterJSON(second.id, data))
    calls.deliver(.clusterJSON(second.id, Data()))
    second.acknowledge(.success(.ok))
    let invalid = BrokerError(kind: .invalidRequest, message: "Bad prompt")
    calls.deliver(.clusterError(first.id, invalid))
    do {
      _ = try await first.task.value
      fail("The first call must receive its own error.")
    } catch let error as BrokerError {
      guard error.kind == .invalidRequest else { throw error }
      expect(error.message) == "Bad prompt"
    }
    let reply = try await second.task.value
    expect(reply) == data
  }

  func testCancellationBeforeAndAfterAcknowledgmentLeavesOtherBatchesActive() async throws {
    let calls = ClusterReplies()
    let other = try await Batch(calls)
    for accepted in [false, true] {
      let batch = try await Batch(calls)
      if accepted { batch.acknowledge(.success(.ok)) }
      batch.task.cancel()
      guard case .failure(let error) = await batch.task.result else {
        fail("The canceled batch returned data.")
        return
      }
      expect(error is CancellationError) == true
      expect(batch.cancellations.count.withLock { $0 }) == 1
      if !accepted { batch.acknowledge(.success(.ok)) }
      calls.deliver(.clusterJSON(batch.id, Data()))
    }
    let data = Data("[[3]]".utf8)
    other.acknowledge(.success(.ok))
    calls.deliver(.clusterJSON(other.id, data))
    let reply = try await other.task.value
    expect(reply) == data
    expect(other.cancellations.count.withLock { $0 }) == 0
  }

  func testAlreadyCancelledTaskDoesNotEnqueueEitherMessage() async {
    let calls = ClusterReplies()
    let task = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await calls.request(
        UUID(),
        send: { _ in fail("A cancelled task cannot submit a request.") },
        cancel: { fail("The broker never received this request.") })
    }
    guard case .failure(let error) = await task.result else {
      fail("The cancelled task returned data.")
      return
    }
    expect(error is CancellationError) == true
  }

  func testRejectedAcknowledgmentDiscardsAnEarlyResult() async throws {
    let calls = ClusterReplies()
    let batch = try await Batch(calls)
    calls.deliver(.clusterJSON(batch.id, Data()))
    let error = BrokerError(kind: .invalidRequest, message: "Rejected request.")
    batch.acknowledge(.success(.error(error)))
    do {
      _ = try await batch.task.value
      fail("An early result cannot override a rejection.")
    } catch let failure as BrokerError {
      guard failure.message == error.message else { throw failure }
    }
  }

  func testDisconnectEndsAllOutstandingBatchesAndRejectsLaterSends() async throws {
    let calls = ClusterReplies()
    let first = try await Batch(calls)
    let second = try await Batch(calls)
    second.acknowledge(.success(.ok))
    expect(calls.disconnected()) == true
    expect(calls.disconnected()) == false
    for batch in [first, second] {
      do {
        _ = try await batch.task.value
        fail("The disconnected cluster must report a failure.")
      } catch let error as BrokerClientError {
        guard case .sessionUnavailable = error else { throw error }
      }
    }
    first.acknowledge(.success(.ok))
    do {
      _ = try await calls.request(
        UUID(),
        send: { _ in fail("A closed client cannot enqueue a batch.") },
        cancel: { fail("A closed client cannot enqueue a cancellation.") })
      fail("A disconnected session must reject the call.")
    } catch let error as BrokerClientError {
      guard case .sessionUnavailable = error else { throw error }
    }
  }
}
