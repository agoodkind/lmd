//
//  EmbeddingJobQueue.swift
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-11.
//  Copyright © 2026, all rights reserved.
//
//  Serializes embedding forwards with a two-lane wait queue. Priority waiters
//  resume before normal waiters; each lane is FIFO internally. With the lane
//  disabled every waiter joins the normal lane, giving strict FIFO. Depth and
//  wait metrics are emitted here so every consumer measures identically.
//

import Foundation
import SwiftLMMetrics

actor EmbeddingJobQueue {
  private static let nanosecondsPerSecond = 1_000_000_000.0

  private let maxConcurrent: Int
  private let laneEnabled: Bool
  private var running = 0

  private struct Waiter {
    let id: UUID
    let continuation: CheckedContinuation<Bool, Never>
  }

  private var priorityWaiters: [Waiter] = []
  private var normalWaiters: [Waiter] = []

  init(maxConcurrent: Int, laneEnabled: Bool) {
    self.maxConcurrent = max(maxConcurrent, 1)
    self.laneEnabled = laneEnabled
  }

  var waitingCount: Int { priorityWaiters.count + normalWaiters.count }

  @discardableResult
  func acquire(priority: Bool) async -> Bool {
    guard !Task.isCancelled else { return false }
    if running < maxConcurrent {
      running += 1
      publishDepth()
      return true
    }
    let waitStarted = DispatchTime.now()
    let id = UUID()
    let priorityLane = priority && laneEnabled
    let admitted: Bool = await withTaskCancellationHandler {
      await withCheckedContinuation { continuation in
        guard !Task.isCancelled else {
          continuation.resume(returning: false)
          return
        }
        let waiter = Waiter(id: id, continuation: continuation)
        if priorityLane {
          priorityWaiters.append(waiter)
        } else {
          normalWaiters.append(waiter)
        }
        publishDepth()
      }
    } onCancel: {
      Task { await self.removeWaiter(id, priority: priorityLane) }
    }
    let waitedSeconds =
      Double(DispatchTime.now().uptimeNanoseconds - waitStarted.uptimeNanoseconds)
      / Self.nanosecondsPerSecond
    SwiftLMMetrics.observeSeconds("lmd_embed_queue_wait_seconds", waitedSeconds)
    return admitted
  }

  private func removeWaiter(_ id: UUID, priority: Bool) {
    let waiter: Waiter
    if priority {
      guard let index = priorityWaiters.firstIndex(where: { $0.id == id }) else { return }
      waiter = priorityWaiters.remove(at: index)
    } else {
      guard let index = normalWaiters.firstIndex(where: { $0.id == id }) else { return }
      waiter = normalWaiters.remove(at: index)
    }
    publishDepth()
    waiter.continuation.resume(returning: false)
  }

  func release() {
    if !priorityWaiters.isEmpty {
      let next = priorityWaiters.removeFirst()
      publishDepth()
      // The resumed waiter inherits this slot, so `running` stays unchanged on handoff.
      next.continuation.resume(returning: true)
      return
    }
    if !normalWaiters.isEmpty {
      let next = normalWaiters.removeFirst()
      publishDepth()
      // The resumed waiter inherits this slot, so `running` stays unchanged on handoff.
      next.continuation.resume(returning: true)
      return
    }
    running = max(running - 1, 0)
    publishDepth()
  }

  private func publishDepth() {
    SwiftLMMetrics.setGauge("lmd_embed_queue_depth", Double(waitingCount))
  }
}
