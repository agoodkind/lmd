//
//  ClusterPipeline.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Dispatch
import Synchronization

private let log = AppLogger.logger(category: "ClusterPipeline")

public struct ClusterPipeline: Sendable {
  // A late reply can refer to the same rank and request as a later token.
  private final class Ticket: Sendable {}

  public struct Stage: Equatable, Sendable {
    public let rank: Int
    public let request: Int
    private let ticket = Ticket()

    init(rank: Int, request: Int) {
      self.rank = rank
      self.request = request
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
      lhs.ticket === rhs.ticket
    }
  }

  private let lastRank: Int
  private var unstarted: Range<Int>
  private var returning: [Int] = []
  private var ready: ArraySlice<Int> = []
  private var advanced: [Stage] = []
  private var outstanding: ArraySlice<Stage> = []

  public init(ranks: Int, requests: Int) throws {
    guard ranks > 0, requests > 0 else {
      throw LayerPartitionRequest.PlanningError.invalid(
        "Provide at least one rank and one request.")
    }
    lastRank = ranks - 1
    unstarted = 0..<requests
  }

  /// Issue one wave in ascending rank order. Complete its stages in that order.
  public mutating func next() throws -> [Stage] {
    guard outstanding.isEmpty else {
      throw LayerPartitionRequest.PlanningError.invalid("Complete the current wave first.")
    }
    var wave: [Stage] = []
    if let request = nextRequest() {
      wave.append(Stage(rank: 0, request: request))
    }
    wave.append(contentsOf: advanced)
    advanced.removeAll(keepingCapacity: true)
    outstanding = wave[...]
    log.debug("cluster.wave_started stages=\(wave.count, privacy: .public)")
    return wave
  }

  /// Handle each reply on the calling thread as soon as its worker finishes.
  /// Complete the stages in rank order after every reply passes validation.
  @preconcurrency
  public static func exchange<Reply: Sendable>(
    _ operations: [@Sendable () throws -> Reply],
    schedule: (@escaping @Sendable () -> Void) -> Void = { operation in
      DispatchQueue.global().async(execute: operation)
    },
    receive: (Int, Reply) throws -> Void
  ) throws {
    guard operations.count > 1 else {
      if let operation = operations.first { try receive(0, operation()) }
      return
    }
    let completed = Mutex<[(Int, Result<Reply, Error>)]>([])
    let replyAvailable = DispatchSemaphore(value: 0)
    for (index, operation) in operations.enumerated() {
      schedule {
        let result = Result { try operation() }
        completed.withLock { $0.append((index, result)) }
        replyAvailable.signal()
      }
    }
    for offset in operations.indices {
      replyAvailable.wait()
      // The coordinator stops workers on other channels as soon as an exchange throws.
      let (index, result) = completed.withLock { $0[offset] }
      try receive(index, result.get())
    }
  }

  public mutating func complete(_ stage: Stage, finished: Bool) throws {
    guard stage == outstanding.first else {
      throw LayerPartitionRequest.PlanningError.invalid("Complete the next outstanding stage.")
    }
    guard !finished || stage.rank == lastRank else {
      throw LayerPartitionRequest.PlanningError.invalid("Only the final rank can finish a request.")
    }
    outstanding.removeFirst()
    if stage.rank < lastRank {
      // Every later rank has a single predecessor and receives at most one request per wave.
      advanced.append(Stage(rank: stage.rank + 1, request: stage.request))
    } else if !finished {
      returning.append(stage.request)
    }
    log.debug(
      "cluster.stage_completed rank=\(stage.rank, privacy: .public) request=\(stage.request, privacy: .public)"
    )
  }

  private mutating func nextRequest() -> Int? {
    if let request = unstarted.popFirst() { return request }
    if ready.isEmpty {
      ready = returning[...]
      returning = []
    }
    return ready.popFirst()
  }
}
