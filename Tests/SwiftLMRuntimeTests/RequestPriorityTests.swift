//
//  RequestPriorityTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMRuntime

final class RequestPriorityTests: XCTestCase {
  private typealias Waiter = (priority: RequestPriority, since: ContinuousClock.Instant)

  func testQueueChoosesHighestPriorityAndKeepsInsertionOrderForTies() {
    let start = ContinuousClock.now
    let waiting: [Waiter] = [
      (.background, start), (.normal, start), (.foreground, start), (.foreground, start),
    ]
    expect(RequestPriority.nextIndex([], now: start)) == nil
    expect(RequestPriority.nextIndex(waiting, now: start)) == 2
    expect(RequestPriority.nextIndex(Array(waiting.prefix(2)), now: start)) == 1
  }

  func testNormalWaiterTiesForegroundAfterTenSeconds() {
    let start = ContinuousClock.now
    let promotion = start.advanced(by: .seconds(10))
    let waiting: [Waiter] = [(.normal, start), (.foreground, start)]
    expect(RequestPriority.nextIndex(waiting, now: promotion.advanced(by: .nanoseconds(-1)))) == 1
    expect(RequestPriority.nextIndex(waiting, now: promotion)) == 0
  }

  func testBackgroundWaiterTiesForegroundAfterTenSecondsWithoutPassingOlderForeground() {
    let start = ContinuousClock.now
    let first = start.advanced(by: .seconds(10))
    let waiting: [Waiter] = [(.background, start), (.normal, start.advanced(by: .seconds(1)))]
    expect(RequestPriority.nextIndex(waiting, now: first.advanced(by: .nanoseconds(-1)))) == 1
    expect(RequestPriority.nextIndex(waiting, now: first)) == 0
    let busy: [Waiter] = [(.background, start), (.foreground, start.advanced(by: .seconds(1)))]
    expect(RequestPriority.nextIndex(busy, now: first.advanced(by: .nanoseconds(-1)))) == 1
    expect(RequestPriority.nextIndex(busy, now: first)) == 0
    let older: [Waiter] = [(.foreground, start), (.background, start)]
    expect(RequestPriority.nextIndex(older, now: first.advanced(by: .seconds(30)))) == 0
  }
}
