//
//  LayerPartitionRequestTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class LayerPartitionRequestTests: XCTestCase {
  func testMinimizesPeakBudgetFractionWithUnequalLayersAndPeers() throws {
    let input = """
      {
        "peers": [{"id": "mini", "availableBytes": 8}, {"id": "studio", "availableBytes": 16}],
        "layerBytes": [3, 4, 6, 2],
        "firstOverheadBytes": 1,
        "lastOverheadBytes": 2
      }
      """
    let request = try JSONDecoder().decode(LayerPartitionRequest.self, from: Data(input.utf8))
    let assignments = try request.plan().assignments
    expect(assignments.map(\.peer)) == ["mini", "studio"]
    expect(assignments.map(\.startLayer)) == [0, 1]
    expect(assignments.map(\.endLayerExclusive)) == [1, 4]
    expect(assignments.map(\.usedBytes)) == [4, 14]
    expect(assignments.map(\.availableBytes)) == [8, 16]
  }

  func testReservesTheOnlyLayerThatFitsTheMiddlePeer() throws {
    let request = LayerPartitionRequest(
      peers: [
        .init(id: "first", availableBytes: 5),
        .init(id: "middle", availableBytes: 1),
        .init(id: "last", availableBytes: 10),
      ],
      layerBytes: [2, 1, 2, 4],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let assignments = try request.plan().assignments
    expect(assignments.map(\.usedBytes)) == [2, 1, 6]
  }

  func testPrefersEarlierCutWhenBothSplitsUseTheSameFraction() throws {
    let request = LayerPartitionRequest(
      peers: [.init(id: "first", availableBytes: 2), .init(id: "last", availableBytes: 2)],
      layerBytes: [1, 1, 1],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let assignments = try request.plan().assignments
    expect(assignments.map(\.usedBytes)) == [1, 2]
  }

  func testRejectsAnImpossibleSplitEvenWhenTotalMemorySuffices() {
    let request = LayerPartitionRequest(
      peers: [.init(id: "first", availableBytes: 5), .init(id: "last", availableBytes: 5)],
      layerBytes: [3, 4, 3],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    expect(try request.plan()).to(throwError(LayerPartitionRequest.PlanningError.infeasible))
  }

  func testDistinguishesOneByteOfHeadroomAcrossLargeBudgets() throws {
    let request = LayerPartitionRequest(
      peers: [.init(id: "first", availableBytes: .max), .init(id: "last", availableBytes: .max)],
      layerBytes: [Int64.max - 2, 1, Int64.max - 1],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let assignments = try request.plan().assignments
    expect(assignments.map(\.usedBytes)) == [Int64.max - 1, Int64.max - 1]
  }

  func testChargesBothOverheadsToASinglePeerWithoutOverflow() {
    let request = LayerPartitionRequest(
      peers: [.init(id: "only", availableBytes: .max)],
      layerBytes: [Int64.max - 1],
      firstOverheadBytes: 1,
      lastOverheadBytes: 1
    )
    expect(try request.plan()).to(throwError(LayerPartitionRequest.PlanningError.infeasible))
  }
}
