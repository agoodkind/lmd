//
//  EmbeddingCancellationTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMBackend
import SwiftLMEmbed
import SwiftLMHostProtocol
import Synchronization
import XCTest

@testable import lmd_model_host

final class EmbeddingCancellationTests: XCTestCase {
  private final class Encoder: EmbeddingBackendProtocol {
    let modelID = "tiny"
    let sizeBytes: Int64 = 1
    let started = AsyncStream<Void>.makeStream()
    let resume = AsyncStream<Void>.makeStream()
    let forwards = Mutex<[[String]]>([])

    func launch() { XCTFail("The host must reuse the loaded encoder.") }
    func shutdown() { resume.continuation.finish() }

    func embed(inputs: [String]) async -> EmbeddingForwardResult {
      forwards.withLock { $0.append(inputs) }
      if inputs == ["pending"] {
        started.continuation.finish()
        for await _ in resume.stream { break }
      }
      // A forward can finish after cancellation. The host must discard its vectors and usage.
      return EmbeddingForwardResult(rows: [[1, 2]], realTokens: 7)
    }
  }

  func testHostCancellationDiscardsTheForwardAndReleasesTheRequestID() async throws {
    let encoder = Encoder()
    let tuning = EmbeddingRuntimeTuning(
      slotBudget: 8,
      maxRows: 1,
      priorityMaxInputs: 1,
      priorityMaxTokens: 1,
      sliceMaxTokens: 2,
      priorityLaneEnabled: true,
      maxConcurrentForwards: 1)
    let host = EmbeddingHost(
      modelPath: encoder.modelID, tuning: tuning, backend: encoder, gpuThread: nil)
    let registry = ChatRequestRegistry()
    let id = UUID()
    for text in ["pending", "next"] {
      let frames = AsyncStream<BackendFrame>.makeStream()
      let completed = AsyncStream<Void>.makeStream()
      let inputs = text == "pending" ? [text, "deferred"] : [text]
      let body = try JSONEncoder().encode(["input": inputs])
      let request = BackendRequest(requestID: id, kind: .embedding, openAIBody: body, stream: false)
      let operation = try XCTUnwrap(
        registry.start(
          request,
          host: host,
          send: { frames.continuation.yield($0) },
          complete: { completed.continuation.yield(()) }))
      if text == "pending" {
        var started = encoder.started.stream.makeAsyncIterator()
        _ = await started.next()
        expect(registry.cancel(id)) == true
        encoder.resume.continuation.finish()
      }
      await operation.value
      frames.continuation.finish()
      completed.continuation.finish()
      var count = 0
      for await _ in completed.stream { count += 1 }
      expect(count) == 1
      expect(registry.cancel(id)) == false
      var replies = [BackendFrame]()
      for await frame in frames.stream { replies.append(frame) }
      if text == "pending" {
        expect(replies) == [.failed(requestID: id, message: "Embedding request canceled.")]
      } else {
        let (width, data) = VectorBlob.encode([[1, 2]])
        expect(replies) == [
          .vectors(requestID: id, dims: width, payload: data),
          .usage(requestID: id, promptTokens: 7, completionTokens: 0),
          .done(requestID: id),
        ]
      }
    }
    expect(encoder.forwards.withLock { $0 }) == [["pending"], ["next"]]
  }

  func testCancelledWaitersLeaveBothLanesBeforeTheRunningForwardFinishes() async {
    let queue = EmbeddingJobQueue(maxConcurrent: 1, laneEnabled: true)
    await queue.acquire(priority: false)
    for priority in [false, true] {
      let waiter = Task { await queue.acquire(priority: priority) }
      while await queue.waitingCount == 0 { await Task.yield() }
      waiter.cancel()
      let admitted = await waiter.value
      let remaining = await queue.waitingCount
      expect(admitted) == false
      expect(remaining) == 0
    }
    await queue.release()
    let admitted = await queue.acquire(priority: false)
    expect(admitted) == true
    await queue.release()
  }
}
