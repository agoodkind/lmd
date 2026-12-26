//
//  BatchAdmissionPromotionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import DFlash
import Nimble
import XCTest
import os

final class BatchAdmissionPromotionTests: XCTestCase {
  func testProgressRestartsThePromotionIntervalUnderContinuedContention() async throws {
    let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
    let admission = BatchAdmission(limit: 1) { clock.withLock { $0 } }
    let foreground = admission.permit(priority: .foreground)
    let background = admission.permit(priority: .background)
    let signal = BatchSignal()
    let admitted = await admission.wait(foreground)
    expect(admitted) == true
    let events = AsyncStream<Void>.makeStream()
    let waiter = Task {
      await admission.wait(background) { _ = events.continuation.yield(()) }
    }
    defer { waiter.cancel() }
    var iterator = events.stream.makeAsyncIterator()
    _ = await iterator.next()

    let permits = [foreground, background]
    let almostTenSeconds = Duration.milliseconds(9_999)
    clock.withLock { $0 = $0.advanced(by: almostTenSeconds) }
    let beforePromotion = await BatchPermit.suspendedIDs(permits, signal: signal)
    expect(beforePromotion).to(beEmpty())

    clock.withLock { $0 = $0.advanced(by: .milliseconds(1)) }
    let firstPromotion = await BatchPermit.suspendedIDs(permits, signal: signal)
    try require(firstPromotion).to(equal([foreground.id]))
    let backgroundAdmitted = await waiter.value
    expect(backgroundAdmitted) == true

    let protectedStep = await BatchPermit.suspendedIDs(permits, signal: signal)
    expect(protectedStep) == [foreground.id]
    let afterProgress = await BatchPermit.suspendedIDs(permits, signal: signal)
    expect(afterProgress) == [background.id]

    clock.withLock { $0 = $0.advanced(by: almostTenSeconds) }
    let beforeSecondPromotion = await BatchPermit.suspendedIDs(permits, signal: signal)
    expect(beforeSecondPromotion) == [background.id]

    clock.withLock { $0 = $0.advanced(by: .milliseconds(1)) }
    let secondPromotion = await BatchPermit.suspendedIDs(permits, signal: signal)
    expect(secondPromotion) == [foreground.id]
    await admission.signal(background)
    await admission.signal(foreground)
  }
}
