//
//  ClusterRebalanceTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class ClusterRebalanceTests: XCTestCase {
  private struct Result: Encodable {
    var timings: [ClusterTiming]
  }

  private func inventory(secondBudget: Int64 = 8) -> LayerPartitionRequest {
    LayerPartitionRequest(
      peers: [
        .init(id: "first", availableBytes: 8),
        .init(id: "second", availableBytes: secondBudget),
      ],
      layerBytes: [2, 2, 2, 2],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0)
  }

  private func sample(steps: Int, cut: Int = 2) -> Result {
    var first = ClusterTiming(peer: "first", layers: 0..<cut, setupMS: 50, transport: nil)
    var second = ClusterTiming(peer: "second", layers: cut..<4, setupMS: 60, transport: nil)
    first.workerPath = .local
    second.workerPath = .local
    first.record(prompt: true, elapsedMS: 40, computeMS: 30)
    second.record(prompt: true, elapsedMS: 80, computeMS: 75)
    for _ in 0..<steps {
      first.record(prompt: false, elapsedMS: 10, computeMS: 10)
      second.record(prompt: false, elapsedMS: 2, computeMS: 2)
    }
    return Result(timings: [first, second])
  }

  private func lines(_ batches: [[Result]]) throws -> Data {
    var data = Data()
    for batch in batches {
      data.append(try JSONEncoder().encode(batch))
      data.append(10)
    }
    return data
  }

  func testBatchLinesWeightComputeAndOverheadByDecodeSteps() throws {
    var short = sample(steps: 0)
    short.timings[0].record(prompt: false, elapsedMS: 6, computeMS: 2)
    short.timings[1].record(prompt: false, elapsedMS: 10, computeMS: 8)
    let data = try lines([[short, sample(steps: 0)], [sample(steps: 3)]])
    var instant = ContinuousClock.now
    let plan = try inventory().rebalanced(using: data, ring: false, sshPeers: []) {
      defer { instant = instant.advanced(by: .microseconds(750)) }
      return instant
    }
    let report = try XCTUnwrap(plan.rebalance)
    expect(report.samples) == 2
    expect(report.decodeSteps) == 4
    expect(report.previousLayerCounts) == [2, 2]
    expect(report.planningMS) == 0.75
    // The first rank averages 4 ms per layer plus 1 ms per step.
    // The second averages 1.75 ms per layer plus 0.5 ms per step.
    expect(report.previousPeakMS) == 9
    expect(report.selectedPeakMS) == 5.75
    expect(plan.assignments.map(\.endLayerExclusive)) == [1, 4]
    expect(plan.assignments.map(\.usedBytes)) == [2, 6]
  }

  func testSingleResultKeepsThePreviousSplitWhenTheFastRankLacksMemory() throws {
    let data = try JSONEncoder().encode(sample(steps: 2))
    let plan = try inventory(secondBudget: 4).rebalanced(using: data, ring: false, sshPeers: [])
    let report = try XCTUnwrap(plan.rebalance)
    expect(report.samples) == 1
    expect(report.decodeSteps) == 2
    expect(report.previousPeakMS) == 10
    expect(report.selectedPeakMS) == 10
    expect(plan.assignments.map(\.usedBytes)) == [4, 4]
  }

  func testRejectsMissingDecodeStepsAndMalformedInput() throws {
    let request = inventory()
    let promptOnly = try lines([[sample(steps: 0)]])
    let truncated = try lines([[sample(steps: 1)]]) + Data("[{".utf8)
    for data in [Data(), Data("[]".utf8), Data("{}".utf8), promptOnly, truncated] {
      expect(try request.rebalanced(using: data, ring: false, sshPeers: [])).to(throwError())
    }
  }

  func testRejectsMixedTopologyEvenWhenTheChangedRowOnlyProcessedThePrompt() throws {
    let request = inventory()
    let valid = sample(steps: 1)
    var reversed = sample(steps: 0)
    reversed.timings.reverse()
    var remote = sample(steps: 0)
    remote.timings[1].workerPath = .ssh
    var ring = sample(steps: 0)
    ring.timings[0].ringSetupMS = 1
    var uneven = valid
    uneven.timings[0].record(prompt: false, elapsedMS: 1, computeMS: 1)
    for invalid in [reversed, remote, ring, uneven, sample(steps: 0, cut: 1)] {
      let data = try lines([[valid], [invalid]])
      expect(try request.rebalanced(using: data, ring: false, sshPeers: [])).to(throwError())
    }
    let local = try JSONEncoder().encode(valid)
    expect(try request.rebalanced(using: local, ring: true, sshPeers: [])).to(throwError())
    expect(try request.rebalanced(using: local, ring: false, sshPeers: ["second"])).to(throwError())
  }

  func testLegacyTransportProbeIdentifiesSSHAndContributesItsMeasuredCost() throws {
    var clock = Duration.zero
    let transport = try ClusterTransport(
      path: .ssh,
      payload: Data(count: ClusterTransport.probeBytes),
      now: { clock },
      exchange: { bytes in
        clock += .milliseconds(2)
        return bytes
      })
    var remote = ClusterTiming(peer: "second", layers: 2..<4, setupMS: 60, transport: transport)
    let transfer = ClusterTransport.Transfer(
      sentBytes: 64, receivedBytes: 32, encodingMS: 1, decodingMS: 1)
    remote.record(prompt: false, elapsedMS: 20, computeMS: 2, transfer: transfer)
    var result = sample(steps: 1)
    result.timings[1] = remote
    let request = inventory()
    let data = try JSONEncoder().encode(result)
    expect(try request.rebalanced(using: data, ring: false, sshPeers: [])).to(throwError())
    let plan = try request.rebalanced(using: data, ring: false, sshPeers: ["second"])
    expect(plan.assignments.map(\.usedBytes)) == [2, 6]
    // Three layers cost 3 ms. The echo and JSON work each add 2 ms.
    expect(plan.rebalance?.selectedPeakMS) == 7

    result.timings[1].workerPath = .local
    let conflict = try JSONEncoder().encode(result)
    expect(try request.rebalanced(using: conflict, ring: false, sshPeers: [])).to(throwError())
    expect(try request.rebalanced(using: conflict, ring: false, sshPeers: ["second"]))
      .to(throwError())
  }
}
