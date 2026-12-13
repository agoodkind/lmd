//
//  LayerPartitionRequest.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "LayerPartitionRequest")

public struct LayerPartitionRequest: Codable, Sendable {
  public struct Peer: Codable, Sendable {
    public let id: String
    public let availableBytes: Int64

    public init(id: String, availableBytes: Int64) {
      self.id = id
      self.availableBytes = availableBytes
    }
  }

  let peers: [Peer]
  let layerBytes: [Int64]
  let firstOverheadBytes: Int64
  let lastOverheadBytes: Int64

  public struct Plan: Encodable, Sendable {
    public let assignments: [Assignment]
  }

  public struct Assignment: Encodable, Sendable {
    public let peer: String
    public let startLayer: Int
    public let endLayerExclusive: Int
    public let usedBytes: Int64
    public let availableBytes: Int64
  }

  enum PlanningError: LocalizedError, Equatable {
    case invalid(String)
    case infeasible

    var errorDescription: String? {
      switch self {
      case .invalid(let message):
        return message
      case .infeasible:
        return """
          The consecutive layers and fixed overhead cannot fit the peer budgets in this order.
          Increase the available memory or change the peer order.
          """
      }
    }
  }

  // Compare fractions exactly, including for byte counts that exceed Double's precision.
  private struct Usage {
    let used: Int64
    let budget: Int64
    let predictedMS: Double?

    func exceeds(_ other: Usage) -> Bool {
      if let predictedMS, let previous = other.predictedMS {
        return predictedMS > previous
      }
      return Int128(used) * Int128(other.budget) > Int128(other.used) * Int128(budget)
    }
  }

  /// Minimize peak memory use by default. Prior measurements select the smallest predicted
  /// peak decode time while keeping each peer within its memory budget.
  public func plan(using timings: [ClusterTiming]? = nil) throws -> Plan {
    try validate()
    if let timings { try validate(timings) }
    let totals = cumulativeBytes()
    var peaks = [0: Usage(used: 0, budget: 1, predictedMS: nil)]
    var choices: [[Int: Assignment]] = []

    // For each prefix of layers, keep only the split with the lowest peak usage.
    // Every later peer has the same remaining layers for any split of that prefix.
    for (index, peer) in peers.enumerated() {
      let remainingPeers = peers.count - index - 1
      let lastEnd = layerBytes.count - remainingPeers
      var nextPeaks: [Int: Usage] = [:]
      var splits: [Int: Assignment] = [:]
      // Try earlier cuts first and keep the first one on a tie.
      for start in peaks.keys.sorted() {
        guard let previous = peaks[start] else { continue }
        let firstEnd = remainingPeers == 0 ? lastEnd : start + 1
        for end in firstEnd...lastEnd {
          let bytes = totals[end] - totals[start]
          guard bytes <= peer.availableBytes else { break }
          let usage = Usage(
            used: Int64(bytes),
            budget: peer.availableBytes,
            predictedMS: timings?[index].predictedMS(layers: end - start)
          )
          let peak = usage.exceeds(previous) ? usage : previous
          if let existing = nextPeaks[end], !existing.exceeds(peak) { continue }
          nextPeaks[end] = peak
          splits[end] = Assignment(
            peer: peer.id,
            startLayer: start,
            endLayerExclusive: end,
            usedBytes: usage.used,
            availableBytes: peer.availableBytes
          )
        }
      }
      guard !splits.isEmpty else { throw PlanningError.infeasible }
      peaks = nextPeaks
      choices.append(splits)
    }

    var end = layerBytes.count
    var assignments: [Assignment] = []
    for splits in choices.reversed() {
      guard let split = splits[end] else { throw PlanningError.infeasible }
      assignments.append(split)
      end = split.startLayer
    }
    log.info(
      "cluster.layers_assigned peers=\(peers.count, privacy: .public) layers=\(layerBytes.count, privacy: .public)"
    )
    return Plan(assignments: assignments.reversed())
  }

  private func validate(_ timings: [ClusterTiming]) throws {
    let mismatch = PlanningError.invalid(
      "Use timing data for the same peers, order and layer count.")
    guard timings.count == peers.count else { throw mismatch }
    var next = 0
    for (timing, peer) in zip(timings, peers) {
      guard timing.peer == peer.id, timing.startLayer == next, timing.endLayerExclusive > next,
        timing.endLayerExclusive <= layerBytes.count
      else { throw mismatch }
      guard timing.decodeSteps > 0, timing.decodeComputeMS > 0, timing.decodeOverheadMS >= 0,
        timing.predictedMS(layers: layerBytes.count).isFinite
      else {
        throw PlanningError.invalid(
          "Rebalancing requires a run with at least one step after the prompt.")
      }
      next = timing.endLayerExclusive
    }
    guard next == layerBytes.count else { throw mismatch }
  }

  // Total bytes across Macs can exceed Int64 even when each assignment fits.
  private func cumulativeBytes() -> [Int128] {
    var totals: [Int128] = [0]
    var total = Int128(firstOverheadBytes)
    for bytes in layerBytes {
      total += Int128(bytes)
      totals.append(total)
    }
    totals[layerBytes.count] += Int128(lastOverheadBytes)
    return totals
  }

  private func validate() throws {
    guard !peers.isEmpty else { throw PlanningError.invalid("Provide at least one peer.") }
    guard layerBytes.count >= peers.count else {
      throw PlanningError.invalid("Provide at least one layer per peer in layerBytes.")
    }
    guard layerBytes.allSatisfy({ $0 > 0 }) else {
      throw PlanningError.invalid("Each layer size in layerBytes must exceed zero.")
    }
    guard firstOverheadBytes >= 0, lastOverheadBytes >= 0 else {
      throw PlanningError.invalid(
        "Use zero or more bytes for firstOverheadBytes and lastOverheadBytes.")
    }
    var identifiers = Set<String>()
    for peer in peers {
      guard !peer.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
        identifiers.insert(peer.id).inserted
      else { throw PlanningError.invalid("Give each peer a unique, nonempty id.") }
      guard peer.availableBytes > 0 else {
        throw PlanningError.invalid("Set availableBytes above zero for \(peer.id).")
      }
    }
  }
}
