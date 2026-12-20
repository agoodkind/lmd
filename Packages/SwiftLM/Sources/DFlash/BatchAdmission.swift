//
//  BatchAdmission.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "BatchAdmission")

package enum GenerationPriority: String, Decodable, Sendable {
  case background, foreground, normal

  private static let foregroundRank = 2

  var rank: Int {
    switch self {
    case .background: 0
    case .normal: 1
    case .foreground: Self.foregroundRank
    }
  }
}

// MARK: - BatchSignal

/// Each producer waits on its own signal when it cannot advance.
/// Buffer a wakeup if an admission or cancellation races the wait.
package final class BatchSignal: Sendable {
  private let events: (stream: AsyncStream<Void>, continuation: AsyncStream<Void>.Continuation)

  package init() {
    events = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
  }
  package func wake() { events.continuation.yield(()) }
  package func wait() async {
    var iterator = events.stream.makeAsyncIterator()
    _ = await iterator.next()
  }
}

// MARK: - BatchPermit

public struct BatchPermit: Sendable {
  package let id = UUID()
  let priority: GenerationPriority
  let admission: BatchAdmission

  package func isSuspended(in ids: Set<UUID>) -> Bool { ids.contains(id) }

  package static func suspendedIDs(_ permits: [BatchPermit], signal: BatchSignal) async -> Set<UUID>
  {
    guard let first = permits.first else { return [] }
    return await first.admission.select(permits, signal: signal)
  }
}

// MARK: - BatchAdmission

/// Each producer can yield its permit between model steps.
package actor BatchAdmission {
  private enum Destination {
    case queued(CheckedContinuation<Bool, Never>)
    case suspended(BatchSignal)
  }

  private struct Pending {
    private static let promotionSeconds = 10
    let id: UUID
    let priority: GenerationPriority
    let since: ContinuousClock.Instant
    let destination: Destination

    func promoted(at instant: ContinuousClock.Instant) -> Bool {
      since.duration(to: instant) >= .seconds(Self.promotionSeconds)
    }

    func rank(at instant: ContinuousClock.Instant) -> Int {
      promoted(at: instant) ? GenerationPriority.foreground.rank + 1 : priority.rank
    }
  }

  private let limit: Int
  nonisolated private let preemption: Bool
  private let now: @Sendable () -> ContinuousClock.Instant
  private var availableSlots: Int
  private var pending: [Pending] = []
  private var admitted: Set<UUID> = []
  private var suspended: Set<UUID> = []
  private var needsProgress: Set<UUID> = []
  // A foreground request can interrupt a normal request that interrupted a background request.
  private static let suspensionLimit = 2

  package init(
    limit: Int,
    preemption: Bool = false,
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }
  ) {
    self.limit = limit
    availableSlots = limit
    self.preemption = preemption
    self.now = now
  }

  package var queued: Int { pending.count - suspended.count }

  package nonisolated func permit(priority: GenerationPriority) -> BatchPermit? {
    preemption ? BatchPermit(priority: priority, admission: self) : nil
  }

  @discardableResult
  package func wait(_ permit: BatchPermit? = nil, onQueue: @Sendable () -> Void = { () }) async
    -> Bool
  {
    guard !Task.isCancelled else { return false }
    if availableSlots > 0 {
      availableSlots -= 1
      if let permit { admitted.insert(permit.id) }
      return true
    }
    let id = permit?.id ?? UUID()
    let granted = await withTaskCancellationHandler {
      await withCheckedContinuation { continuation in
        pending.append(
          Pending(
            id: id,
            priority: permit?.priority ?? .normal,
            since: now(),
            destination: .queued(continuation)))
        onQueue()
      }
    } onCancel: {
      Task { await self.cancel(id) }
    }
    if granted {
      if let permit {
        admitted.insert(permit.id)
        needsProgress.insert(permit.id)
      }
      if Task.isCancelled {
        signal(permit)
        return false
      }
    }
    return granted
  }

  private func cancel(_ id: UUID) {
    guard let index = pending.firstIndex(where: { $0.id == id }),
      case .queued(let continuation) = pending[index].destination
    else { return }
    pending.remove(at: index)
    continuation.resume(returning: false)
  }

  // Keep arrival order for ties. A suspended row can trade places with a
  // running row even when both suspension slots are in use.
  private func next(at instant: ContinuousClock.Instant, canStart: (Pending) -> Bool) -> Int? {
    guard preemption else { return pending.indices.first }
    var best: Int?
    var highest = -1
    for (index, request) in pending.enumerated() {
      let rank = request.rank(at: instant)
      if rank > highest, canStart(request) {
        highest = rank
        best = index
      }
    }
    return best
  }

  private func grant(_ index: Int, advancing: Set<UUID> = []) {
    let request = pending.remove(at: index)
    switch request.destination {
    case .queued(let continuation):
      continuation.resume(returning: true)
    case .suspended(let signal):
      suspended.remove(request.id)
      if !advancing.contains(request.id) { needsProgress.insert(request.id) }
      signal.wake()
    }
  }

  // Only a row scheduled for this step can lose its progress guarantee.
  // Suspending it again after the step starts a new ten-second interval.
  func select(_ permits: [BatchPermit], signal: BatchSignal) -> Set<UUID> {
    guard !pending.isEmpty || !needsProgress.isEmpty else { return [] }
    let protected = needsProgress
    let available = Set(permits.map(\.id))
    needsProgress.subtract(available)
    guard !pending.isEmpty else { return suspended }
    let instant = now()
    let running = permits.filter { permit in
      admitted.contains(permit.id) && !suspended.contains(permit.id)
        && !protected.contains(permit.id)
    }
    func victim(for request: Pending) -> BatchPermit? {
      let promoted = request.promoted(at: instant)
      let eligible = running.filter { candidate in
        request.priority.rank > candidate.priority.rank
          || (promoted && request.priority.rank < candidate.priority.rank)
      }
      return eligible.min { $0.priority.rank < $1.priority.rank }
    }

    guard
      let index = next(
        at: instant,
        canStart: { request in
          if case .queued = request.destination, suspended.count >= Self.suspensionLimit {
            return false
          }
          return victim(for: request) != nil
        }), let row = victim(for: pending[index])
    else { return suspended }
    grant(index, advancing: available)
    suspended.insert(row.id)
    pending.append(
      Pending(id: row.id, priority: row.priority, since: instant, destination: .suspended(signal)))
    return suspended
  }

  package func signal(_ permit: BatchPermit? = nil) {
    if let permit {
      guard admitted.remove(permit.id) != nil else { return }
      needsProgress.remove(permit.id)
      if suspended.remove(permit.id) != nil {
        // The running request already owns this permit.
        if let index = pending.firstIndex(where: { $0.id == permit.id }),
          case .suspended(let signal) = pending.remove(at: index).destination
        {
          signal.wake()
        }
        return
      }
    }
    if let index = next(at: now(), canStart: { _ in true }) {
      grant(index)
    } else {
      availableSlots = min(availableSlots + 1, limit)
    }
  }
}
