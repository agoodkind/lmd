//
//  ClusterRebalance.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ClusterRebalance")

public struct ClusterRebalance: Encodable, Sendable {
  public let samples: Int
  public let decodeSteps: Int
  public let previousLayerCounts: [Int]
  public let previousPeakMS: Double
  public let selectedPeakMS: Double
  public let planningMS: Double
}

// MARK: - LayerPartitionRequest

extension LayerPartitionRequest {
  /// A worker pays for its assigned layers and one channel exchange per decode step.
  struct DecodeCost {
    let layerMS: Double
    let exchangeMS: Double

    func predictedMS(layers: Int) -> Double {
      layerMS * Double(layers) + exchangeMS
    }
  }

  struct DecodeProfile {
    private struct Total {
      var computeMS = 0.0
      var exchangeMS = 0.0
    }

    private var totals: [Total] = []
    private(set) var counts: [Int] = []
    private(set) var samples = 0
    private(set) var steps = 0

    mutating func add(_ row: [ClusterTiming], for request: LayerPartitionRequest) throws {
      let mismatch = PlanningError.invalid(
        "Use timing data for the same peers, order and layer ranges.")
      guard let first = row.first, row.count == request.peers.count else { throw mismatch }
      var next = 0
      var layers: [Int] = []
      for (timing, peer) in zip(row, request.peers) {
        guard timing.peer == peer.id, timing.startLayer == next,
          timing.endLayerExclusive > next, timing.endLayerExclusive <= request.layerBytes.count
        else { throw mismatch }
        guard timing.decodeSteps >= 0, timing.decodeSteps == first.decodeSteps else {
          throw PlanningError.invalid("Every worker must report the same decode step count.")
        }
        layers.append(timing.endLayerExclusive - next)
        next = timing.endLayerExclusive
      }
      guard next == request.layerBytes.count else { throw mismatch }
      if counts.isEmpty {
        counts = layers
        totals = Array(repeating: Total(), count: row.count)
      }
      guard counts == layers else { throw mismatch }
      // A stop during prompt processing contributes no decode measurements.
      guard first.decodeSteps > 0 else { return }
      try accumulate(row, count: first.decodeSteps)
    }

    private mutating func accumulate(_ row: [ClusterTiming], count: Int) throws {
      guard count <= Int.max - steps else {
        throw PlanningError.invalid("The report exceeds the supported number of decode steps.")
      }
      for (index, timing) in row.enumerated() {
        let fixed = timing.predictedOverheadMS
        guard timing.decodeComputeMS > 0, timing.decodeOverheadMS >= 0,
          fixed >= 0, fixed.isFinite
        else { throw PlanningError.invalid("Check worker compute and transport measurements.") }
        totals[index].computeMS += timing.decodeComputeMS
        totals[index].exchangeMS += fixed * Double(count)
      }
      steps += count
      samples += 1
    }

    func costs() throws -> [DecodeCost] {
      guard steps > 0 else {
        throw PlanningError.invalid(
          "Rebalancing requires a run with at least one step after the prompt.")
      }
      let layers = counts.reduce(0, +)
      return try zip(totals, counts).map { total, count in
        let cost = DecodeCost(
          layerMS: total.computeMS / Double(steps) / Double(count),
          exchangeMS: total.exchangeMS / Double(steps))
        guard cost.predictedMS(layers: layers).isFinite else {
          throw PlanningError.invalid("Worker timings exceed the supported duration.")
        }
        return cost
      }
    }
  }

  /// Read a single inference result or the arrays that persistent workers write per batch.
  public func rebalanced(
    using data: Data,
    ring: Bool,
    sshPeers: Set<String>,
    now: () -> ContinuousClock.Instant = { .now }
  ) throws -> Plan {
    let profile = try decodeProfile(data, ring: ring, sshPeers: sshPeers)
    let costs = try profile.costs()
    let start = now()
    var selected = try plan(costs: costs)
    let elapsed = (now() - start) / .milliseconds(1)
    func peak(_ counts: [Int]) -> Double {
      zip(costs, counts).map { $0.predictedMS(layers: $1) }.max() ?? 0
    }
    selected.rebalance = ClusterRebalance(
      samples: profile.samples,
      decodeSteps: profile.steps,
      previousLayerCounts: profile.counts,
      previousPeakMS: peak(profile.counts),
      selectedPeakMS: peak(selected.assignments.map { $0.endLayerExclusive - $0.startLayer }),
      planningMS: elapsed)
    log.info("cluster.rebalanced steps=\(profile.steps, privacy: .public)")
    return selected
  }

  private struct Result: Decodable {
    let timings: [ClusterTiming]

    func validate(ring: Bool, sshPeers: Set<String>) throws {
      for sample in timings {
        guard (sample.ringSetupMS != nil) == ring else {
          throw PlanningError.invalid("Use the same TCP Ring setting when rebalancing.")
        }
        let path: ClusterTransport.Path = sshPeers.contains(sample.peer) ? .ssh : .local
        guard sample.workerPath == nil || sample.workerPath == path,
          sample.transport == nil || sample.transport?.path == path
        else {
          throw PlanningError.invalid(
            "Use the same local or SSH worker for \(sample.peer) when rebalancing.")
        }
      }
    }
  }

  private func decodeProfile(_ data: Data, ring: Bool, sshPeers: Set<String>) throws
    -> DecodeProfile
  {
    var profile = DecodeProfile()
    let decoder = JSONDecoder()
    func add(_ row: Result) throws {
      try row.validate(ring: ring, sshPeers: sshPeers)
      try profile.add(row.timings, for: self)
    }
    do {
      let whitespace = Set(" \t\r\n".utf8)
      if data.first(where: { !whitespace.contains($0) }) == UInt8(ascii: "[") {
        for line in data.split(separator: UInt8(ascii: "\n")) {
          if line.allSatisfy(whitespace.contains) { continue }
          let batch = try decoder.decode([Result].self, from: line)
          guard !batch.isEmpty else { throw PlanningError.invalid("Supply a nonempty batch.") }
          for row in batch { try add(row) }
        }
      } else {
        try add(decoder.decode(Result.self, from: data))
      }
    } catch is DecodingError {
      throw PlanningError.invalid(
        "Provide a cluster infer result or one JSON array of results per batch line.")
    }
    return profile
  }
}
