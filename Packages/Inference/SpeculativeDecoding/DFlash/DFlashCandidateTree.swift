//
//  DFlashCandidateTree.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// Copyright 2026 SwiftLM Contributors
// See LICENSE for the MIT license.

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "DFlashCandidateTree")

/// The anchor precedes every root. A parent index always refers to an earlier node.
struct DFlashCandidateTree: Sendable {
  static let maximumNodes = 16
  static let maximumChildren = 4

  struct Node: Equatable, Sendable {
    let token: Int
    let parent: Int?
  }

  typealias Candidate = (token: Int, score: Float)

  private struct Proposal {
    let node: Node
    let depth: Int
    let logProbability: Double
  }

  let nodes: [Node]

  init() { nodes = [] }

  /// A nil predecessor asks for scores conditioned on the verified anchor.
  init(depth: Int, nodeBudget: Int, candidates: (Int, Int?) -> [Candidate]) {
    let limit = min(nodeBudget, Self.maximumNodes)
    guard limit > 0, depth > 0 else {
      nodes = []
      return
    }
    var selected = [Node]()
    var pending = [Proposal]()

    func expand(after parent: Int?, slot: Int, prefix: Double) -> [Proposal] {
      guard slot < depth, selected.count < limit else { return [] }
      let row = candidates(slot, parent.map { selected[$0].token })
      // Keep the first occurrence on ties to match argMax.
      let ranked = row.enumerated().filter(\.element.score.isFinite).sorted { left, right in
        left.element.score == right.element.score
          ? left.offset < right.offset : left.element.score > right.element.score
      }
      guard let first = ranked.first else { return [] }
      var seen = Set<Int>()
      let choices = ranked.filter { seen.insert($0.element.token).inserted }
      let maximum = Double(first.element.score)
      // The whole shortlist contributes to the denominator before the fanout limit.
      let denominator = Foundation.log(
        choices.reduce(0.0) { total, choice in
          total + exp(Double(choice.element.score) - maximum)
        })
      return choices.prefix(Self.maximumChildren).map { choice in
        Proposal(
          node: Node(token: choice.element.token, parent: parent),
          depth: slot + 1,
          logProbability: prefix + (Double(choice.element.score) - maximum) - denominator)
      }
    }

    // Reserve the greedy path before spending the remaining budget on alternatives.
    var row = expand(after: nil, slot: 0, prefix: 0)
    while let best = row.first {
      pending.append(contentsOf: row.dropFirst())
      selected.append(best.node)
      row = expand(after: selected.count - 1, slot: best.depth, prefix: best.logProbability)
    }
    // A child cannot exceed its parent's probability. Select the most likely pending path.
    while selected.count < limit,
      let index = pending.indices.max(by: { left, right in
        pending[left].logProbability < pending[right].logProbability
      })
    {
      let next = pending.remove(at: index)
      selected.append(next.node)
      pending.append(
        contentsOf: expand(
          after: selected.count - 1, slot: next.depth, prefix: next.logProbability))
    }
    nodes = selected
  }

  func child(of parent: Int?, token: Int) -> Int? {
    nodes.firstIndex { $0.parent == parent && $0.token == token }
  }

  /// Advance the target only along the path it selects. Each call commits its input.
  func verify(
    anchor: Int, stops: Set<Int>, follow: (Int) throws -> Int
  ) rethrows -> (committed: [Int], next: Int) {
    var committed = [anchor]
    var parent: Int?
    while true {
      let next = try follow(committed[committed.count - 1])
      guard !stops.contains(next), let child = child(of: parent, token: next) else {
        return (committed, next)
      }
      committed.append(next)
      parent = child
    }
  }

  func path(after parent: Int?) -> [Int] {
    var path = [Int]()
    var previous = parent
    while let index = nodes.firstIndex(where: { $0.parent == previous }) {
      path.append(index)
      previous = index
    }
    return path
  }
}
