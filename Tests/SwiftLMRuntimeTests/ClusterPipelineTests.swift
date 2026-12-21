//
//  ClusterPipelineTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import SwiftLMRuntime
import XCTest

final class ClusterPipelineTests: XCTestCase {
  func testExchangeReportsTheLastRankImmediatelyAndCompletesInStageOrder() throws {
    var pipeline = try ClusterPipeline(ranks: 2, requests: 2)
    let first = try XCTUnwrap(pipeline.next().first)
    try pipeline.complete(first, finished: false)
    let stages = try pipeline.next()
    let operations: [@Sendable () throws -> ClusterPipeline.Stage] = stages.map { stage in
      { stage }
    }
    var pending: [@Sendable () -> Void] = []
    var replies: [ClusterPipeline.Stage] = []
    try ClusterPipeline.exchange(
      operations,
      schedule: { operation in
        pending.append(operation)
        if pending.count == stages.count {
          for run in pending.reversed() { run() }
        }
      },
      receive: { index, reply in
        expect(reply) == stages[index]
        replies.append(reply)
      })
    expect(replies.map(\.rank)) == [1, 0]
    for stage in stages {
      try pipeline.complete(stage, finished: stage.rank == 1)
    }
    expect(try pipeline.next().map(\.request)) == [1]
  }

  func testExchangeRejectsABadPredictionBeforeWaitingForABlockedRank() throws {
    var generation = try ClusterGeneration(
      prompt: [0], maximum: 2, contextLength: 8, vocabularySize: 8, stopTokens: [])
    let operations: [@Sendable () throws -> Int32] = [{ 1 }, { 8 }]
    var blocked: (@Sendable () -> Void)?
    expect(
      try ClusterPipeline.exchange(
        operations,
        schedule: { operation in
          if blocked == nil {
            blocked = operation
          } else {
            operation()
          }
        },
        receive: { _, token in try generation.accept(token) })
    ).to(throwError())
    blocked?()
    expect(generation.generatedTokens).to(beEmpty())
  }

  func testWorkerFailureDiscardsALaterReplyFromAnotherRequest() throws {
    enum WorkerError: Error, Equatable { case exited }

    var pipeline = try ClusterPipeline(ranks: 2, requests: 2)
    let first = try XCTUnwrap(pipeline.next().first)
    try pipeline.complete(first, finished: false)
    let stages = try pipeline.next()
    expect(stages.map(\.rank)) == [0, 1]
    expect(stages.map(\.request)) == [1, 0]

    let ready = try XCTUnwrap(stages.first)
    let operations: [@Sendable () throws -> ClusterPipeline.Stage] = [
      { ready }, { throw WorkerError.exited },
    ]
    var pending: [@Sendable () -> Void] = []
    var replies: [ClusterPipeline.Stage] = []
    expect(
      try ClusterPipeline.exchange(
        operations,
        schedule: { operation in
          pending.append(operation)
          if pending.count == operations.count {
            for run in pending.reversed() { run() }
          }
        },
        receive: { _, reply in replies.append(reply) })
    ).to(throwError(WorkerError.exited))
    expect(replies).to(beEmpty())
  }

  func testSingleExchangeRunsInline() throws {
    var value = 0
    try ClusterPipeline.exchange(
      [{ @Sendable in 17 }],
      schedule: { operation in
        fail("A single rank must run on the caller.")
        operation()
      },
      receive: { _, reply in value = reply })
    expect(value) == 17
  }

  func testLaterRanksOverlapNewRequestsAndDrainAfterDifferentTokenCounts() throws {
    var pipeline = try ClusterPipeline(ranks: 3, requests: 2)
    let waves = [
      [[0, 0]],
      [[0, 1], [1, 0]],
      [[1, 1], [2, 0]],
      [[0, 0], [2, 1]],
      [[1, 0]],
      [[2, 0]],
    ]
    var remaining = [2, 1]
    for expected in waves {
      let stages = try pipeline.next()
      expect(stages.map { [$0.rank, $0.request] }) == expected
      for stage in stages {
        if stage.rank == 2 { remaining[stage.request] -= 1 }
        try pipeline.complete(stage, finished: remaining[stage.request] == 0)
      }
    }
    expect(remaining) == [0, 0]
    expect(try pipeline.next()).to(beEmpty())
  }

  func testRankZeroQueuesReturningRequestsBehindEarlierArrivals() throws {
    var pipeline = try ClusterPipeline(ranks: 1, requests: 3)
    let order = [0, 1, 2, 0, 2, 0]
    for (index, expected) in order.enumerated() {
      let stages = try pipeline.next()
      expect(stages.map(\.request)) == [expected]
      let stage = try XCTUnwrap(stages.first)
      expect(stage.rank) == 0
      try pipeline.complete(stage, finished: [1, 4, 5].contains(index))
    }
    expect(try pipeline.next()).to(beEmpty())
  }

  func testRejectsInvalidDimensionsAndOutOfOrderCompletionsWithoutAdvancing() throws {
    for invalid in [0, -1] {
      expect(try ClusterPipeline(ranks: invalid, requests: 1)).to(throwError())
      expect(try ClusterPipeline(ranks: 1, requests: invalid)).to(throwError())
    }
    var pipeline = try ClusterPipeline(ranks: 2, requests: 2)
    let first = try XCTUnwrap(pipeline.next().first)
    expect(try pipeline.complete(first, finished: true)).to(throwError())
    expect(try pipeline.next()).to(throwError())
    try pipeline.complete(first, finished: false)
    expect(try pipeline.complete(first, finished: false)).to(throwError())
    let stages = try pipeline.next()
    let initial = try XCTUnwrap(stages.first)
    let final = try XCTUnwrap(stages.last)
    expect(try pipeline.complete(final, finished: true)).to(throwError())
    try pipeline.complete(initial, finished: false)
    expect(try pipeline.next()).to(throwError())
    try pipeline.complete(final, finished: true)
    let last = try XCTUnwrap(pipeline.next().first)
    expect(last.request) == 1
    try pipeline.complete(last, finished: true)
    expect(try pipeline.next()).to(beEmpty())
  }

  func testRejectsStaleRepliesWhenRankAndRequestRepeat() throws {
    var pipeline = try ClusterPipeline(ranks: 1, requests: 1)
    let previous = try XCTUnwrap(pipeline.next().first)
    try pipeline.complete(previous, finished: false)
    let current = try XCTUnwrap(pipeline.next().first)
    expect(try pipeline.complete(previous, finished: true)).to(throwError())
    try pipeline.complete(current, finished: true)
    expect(try pipeline.next()).to(beEmpty())
  }
}
