//
//  ClusterRingTimingTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class ClusterRingTimingTests: XCTestCase {
  func testRingReportSeparatesPromptFromAccumulatedDecodeTransfers() throws {
    var timing = ClusterTiming(peer: "middle", layers: 2..<4, setupMS: 1, transport: nil)
    timing.workerPath = .local
    timing.recordRing(
      prompt: true, computeMS: 30, sendMS: 7, sentBytes: 516, receiveWaitMS: 50, receivedBytes: 260)
    timing.recordRing(
      prompt: false, computeMS: 12, sendMS: 3, sentBytes: 68, receiveWaitMS: 19, receivedBytes: 36)
    timing.recordRing(
      prompt: false, computeMS: 8, sendMS: 1, sentBytes: 68, receiveWaitMS: 17, receivedBytes: 36)

    let data = try JSONEncoder().encode(timing)
    let report = try JSONDecoder().decode(ClusterTiming.self, from: data)
    expect(report.workerPath) == .local
    expect(report.ringSentBytes) == 652
    expect(report.ringPrompt?.sentBytes) == 516
    expect(report.ringPrompt?.receivedBytes) == 260
    expect(report.ringPrompt?.sendMS) == 7
    expect(report.ringPrompt?.receiveWaitMS) == 50
    expect(report.ringDecode?.sentBytes) == 136
    expect(report.ringDecode?.receivedBytes) == 72
    expect(report.ringDecode?.sendMS) == 4
    expect(report.ringDecode?.receiveWaitMS) == 36
    expect(report.promptOverheadMS) == 7
    expect(report.decodeOverheadMS) == 4
    // Each step averages 10 ms of compute for two layers and 2 ms of sending.
    expect(report.predictedMS(layers: 1)) == 7
  }

  func testMeasuredRingSeparatesControlFramesFromActivationTransfers() throws {
    var instant = Duration.zero
    let channel = try ClusterTransport(
      path: .local,
      payload: Data(count: ClusterTransport.probeBytes),
      now: { instant },
      exchange: { bytes in
        instant += .milliseconds(2)
        return bytes
      })
    var timing = ClusterTiming(peer: "middle", layers: 2..<4, setupMS: 1, transport: channel)
    let control = ClusterTransport.Transfer(
      sentBytes: 100, receivedBytes: 200, encodingMS: 2, decodingMS: 1)
    timing.recordRing(
      prompt: false,
      computeMS: 12,
      sendMS: 3,
      sentBytes: 68,
      receiveWaitMS: 16,
      receivedBytes: 36,
      control: (control, 40))
    expect(timing.transport?.decode.sentBytes) == 100
    expect(timing.transport?.decode.receivedBytes) == 200
    expect(timing.transport?.decode.transferAndSchedulingMS) == 6
    expect(timing.ringDecode?.sentBytes) == 68
    expect(timing.ringDecode?.receivedBytes) == 36
    // Placement includes the echo, JSON, computation and send. Earlier ranks own the wait.
    expect(timing.predictedMS(layers: 2)) == 20
  }

  func testEarlierRingReportsKeepTheirPlacementEstimate() throws {
    let data = Data(
      """
      {"peer":"first","startLayer":0,"endLayerExclusive":2,"setupMS":1,
       "ringSentBytes":104,"promptComputeMS":6,"promptOverheadMS":2,
       "decodeComputeMS":4,"decodeOverheadMS":1,"decodeSteps":1}
      """.utf8)
    var report = try JSONDecoder().decode(ClusterTiming.self, from: data)
    expect(report.workerPath) == nil
    expect(report.predictedMS(layers: 2)) == 5
    report.recordRing(prompt: false, computeMS: 6, sendMS: 3, sentBytes: 36)
    expect(report.ringSentBytes) == 140
    expect(report.ringDecode?.receiveWaitMS) == 0
    expect(report.ringDecode?.receivedBytes) == 0
    expect(report.predictedMS(layers: 2)) == 7
  }
}
