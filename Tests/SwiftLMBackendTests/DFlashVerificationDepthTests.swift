//
//  DFlashVerificationDepthTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import DFlash

final class DFlashVerificationDepthTests: XCTestCase {
  private func observe(
    _ depth: inout DFlashVerificationDepth,
    cycles: Int,
    accepting limit: Int,
    draft: Int = 100,
    verify: Int = 100,
    replay: Int = 100
  ) {
    for _ in 0..<cycles {
      let proposed = depth.blockLength(remaining: 100) - 1
      depth.record(
        proposed: proposed,
        accepted: min(proposed, limit),
        draftNs: draft,
        verifyNs: verify,
        replayNs: replay)
    }
  }

  func testIgnoresClippingAndPreservesAnchorOnlyConfiguration() {
    let single = DFlashVerificationDepth(maximum: 1, sampled: false)
    expect(single.blockLength(remaining: 12)) == 1
    expect(single.blockLength(remaining: 0)) == 0
    var depth = DFlashVerificationDepth(maximum: 8, sampled: false)
    for remaining in [7, 3, 2, 1, 4, 4, 4] {
      let length = depth.blockLength(remaining: remaining)
      expect(length) == remaining
      depth.record(proposed: length - 1, accepted: 0, draftNs: 100, verifyNs: 100, replayNs: 10)
    }
    expect(depth.blockLength(remaining: 100)) == 8
    observe(&depth, cycles: 3, accepting: 2)
    expect(depth.blockLength(remaining: 100)) == 3
    expect(depth.blockLength(remaining: 1)) == 1
  }

  func testOneStallAndOneRejectedBlockDoNotShortenTheNextBlock() {
    var depth = DFlashVerificationDepth(maximum: 8, sampled: false)
    observe(&depth, cycles: 1, accepting: 0, verify: 1_000_000)
    expect(depth.blockLength(remaining: 20)) == 8
    observe(&depth, cycles: 2, accepting: 7)
    expect(depth.blockLength(remaining: 20)) == 8
    observe(&depth, cycles: 3, accepting: 0, draft: 0, verify: 0, replay: 0)
    expect(depth.blockLength(remaining: 20)) == 8
  }

  func testDraftVerificationAndRollbackEachAffectTheMeasuredWinner() {
    for (draft, verify, replay, expected) in [
      (80, 80, 80, 2), (180, 80, 80, 8), (80, 180, 80, 8), (80, 80, 180, 8),
    ] {
      var depth = DFlashVerificationDepth(maximum: 8, sampled: false)
      observe(&depth, cycles: 3, accepting: 0)
      expect(depth.blockLength(remaining: 20)) == 2
      observe(&depth, cycles: 1, accepting: 0, verify: 1_000_000)
      observe(&depth, cycles: 2, accepting: 0, draft: draft, verify: verify, replay: replay)
      expect(depth.blockLength(remaining: 20)) == expected
    }
  }

  func testUsesTimePerCommittedTokenIncludingTheAnchor() {
    for (verify, expected) in [(180, 3), (220, 8)] {
      var depth = DFlashVerificationDepth(maximum: 8, sampled: false)
      // The initial block commits three tokens in 300 ns.
      observe(&depth, cycles: 3, accepting: 2)
      expect(depth.blockLength(remaining: 20)) == 3
      // The shorter block commits two tokens in either 180 or 220 ns.
      observe(&depth, cycles: 3, accepting: 1, draft: 0, verify: verify, replay: 0)
      expect(depth.blockLength(remaining: 20)) == expected
    }
  }

  func testEveryCommittedTokenCountsWhenMostRoundsReject() {
    for sampled in [false, true] {
      var depth = DFlashVerificationDepth(maximum: 8, sampled: sampled)
      let accepted = sampled ? [0, 0, 0, 7, 7] : [0, 0, 7]
      for count in accepted {
        observe(&depth, cycles: 1, accepting: count, draft: 0, verify: 100, replay: 0)
      }
      expect(depth.blockLength(remaining: 20)) == 2
      // Both windows cost the same. Width eight commits 10 versus 4 tokens
      // when greedy and 19 versus 7 when sampled.
      for count in accepted {
        observe(&depth, cycles: 1, accepting: count, draft: 0, verify: 100, replay: 0)
      }
      expect(depth.blockLength(remaining: 20)) == 8
    }
  }

  func testSustainedSlowMinimumWidthRechecksTheFullBlock() {
    for sampled in [false, true] {
      let window = sampled ? 5 : 3
      var depth = DFlashVerificationDepth(maximum: 8, sampled: sampled)
      observe(&depth, cycles: window, accepting: 0)
      observe(&depth, cycles: window, accepting: 0, verify: 50)
      expect(depth.blockLength(remaining: 20)) == 2
      observe(&depth, cycles: 4 * window - 1, accepting: 0, verify: 500)
      expect(depth.blockLength(remaining: 20)) == 2
      observe(&depth, cycles: 1, accepting: 0, verify: 500)
      expect(depth.blockLength(remaining: 20)) == 8
      observe(&depth, cycles: window, accepting: 0)
      expect(depth.blockLength(remaining: 20)) == 8
    }
  }

  func testSampledAndGreedyRequestsLearnAndRecoverIndependently() {
    for sampled in [false, true] {
      let window = sampled ? 5 : 3
      var depth = DFlashVerificationDepth(maximum: 8, sampled: sampled)
      observe(&depth, cycles: window - 1, accepting: 0)
      expect(depth.blockLength(remaining: 20)) == 8
      observe(&depth, cycles: 1, accepting: 0)
      expect(depth.blockLength(remaining: 20)) == 2
      observe(&depth, cycles: window * 6, accepting: 0, verify: 50)
      expect(depth.blockLength(remaining: 20)) == 2
      observe(&depth, cycles: window, accepting: 1, verify: 50)
      expect(depth.blockLength(remaining: 20)) == 8
      observe(&depth, cycles: window * 5, accepting: 7)
      expect(depth.blockLength(remaining: 20)) == 8
    }
  }
}
