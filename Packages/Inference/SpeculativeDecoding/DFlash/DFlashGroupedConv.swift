//
//  DFlashGroupedConv.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXNN

private let log = AppLogger.logger(category: "DFlashGroupedConv")

/// Each block starts with a verified token. Both kernels depend on the sublayer input.
final class DFlashGroupedConv: Module {
  static let sideCount = 2
  private static let compiledTaps = 2
  @ParameterInfo(key: "base_kernel") var base: MLXArray
  @ModuleInfo(key: "kernel_projection") var projection: Linear
  let taps: Int
  let group: Int

  // Each layer supplies its own weights and coefficients to the shared Metal graph.
  private static let inputConv = MLX.compile { @Sendable values, base, delta in
    apply(values, base: base, delta: delta, side: 0)
  }
  private static let outputConv = MLX.compile { @Sendable values, base, delta in
    apply(values, base: base, delta: delta, side: 1)
  }

  init(width: Int, taps: Int, group: Int) {
    self.taps = taps
    self.group = group
    _base.wrappedValue = MLXArray.zeros([Self.sideCount, taps, width])
    _projection.wrappedValue = Linear(width, Self.sideCount * taps * (width / group), bias: false)
  }

  func callAsFunction(_ x: MLXArray, body: (MLXArray) -> MLXArray) -> MLXArray {
    let (batch, length, width) = x.shape3
    let groups = width / group
    let delta = projection(x).reshaped(batch, length, Self.sideCount, taps, groups)
    if taps == Self.compiledTaps, length > 1, Device.defaultDevice().deviceType == .gpu {
      let input = Self.inputConv(x, base, delta)
      return Self.outputConv(body(input), base, delta)
    }

    let input = Self.apply(x, base: base, delta: delta, side: 0)
    return Self.apply(body(input), base: base, delta: delta, side: 1)
  }

  static func apply(_ values: MLXArray, base: MLXArray, delta: MLXArray, side: Int) -> MLXArray {
    let (batch, length, width) = values.shape3
    let groups = delta.dim(-1)
    let groupSize = width / groups
    let grouped = values.reshaped(batch, length, groups, groupSize)
    var result = MLXArray.zeros(grouped.shape, dtype: values.dtype)
    for tap in 0..<min(base.dim(1), length) {
      let kernel = base[side, tap].reshaped(groups, groupSize)
      let correction = delta[0..., 0..., side, tap, 0..., .newAxis]
      let shifted: MLXArray
      if tap == 0 {
        shifted = grouped
      } else {
        let pad = MLXArray.zeros([batch, tap, groups, groupSize], dtype: values.dtype)
        shifted = concatenated([pad, grouped[0..., ..<(length - tap)]], axis: 1)
      }
      result = MLX.add(result, shifted * (kernel + correction))
    }
    return result.reshaped(values.shape)
  }
}

// MARK: - DFlashCandidateSelector

/// The selector conditions each greedy choice on the preceding token, starting with the anchor.
final class DFlashCandidateSelector: Module {
  @ParameterInfo(key: "predecessor_codebook") var predecessors: MLXArray
  @ParameterInfo(key: "successor_codebook") var successors: MLXArray
  @ModuleInfo(key: "hidden_projection") var projection: Linear
  let topK: Int
  let multiplier: Float
  let softcap: Float?
  let capAfterCorrection: Bool

  init(
    width: Int,
    vocabulary: Int,
    rank: Int,
    topK: Int,
    multiplier: Float,
    softcap: Float?,
    capAfterCorrection: Bool = false
  ) {
    self.topK = topK
    self.multiplier = multiplier
    self.softcap = softcap
    self.capAfterCorrection = capAfterCorrection
    _predecessors.wrappedValue = MLXArray.zeros([vocabulary, rank])
    _successors.wrappedValue = MLXArray.zeros([vocabulary, rank])
    _projection.wrappedValue = Linear(width, rank, bias: false)
  }

  private struct Shortlist {
    let ids: MLXArray
    let candidates: MLXArray
    let unary: MLXArray
    let features: MLXArray
    let keys: MLXArray
  }

  private func shortlist(hidden: MLXArray, logits: MLXArray, suppress: MLXArray?) -> Shortlist {
    let scores = logits.asType(.float32)
    let allowed = suppress.map { MLX.where($0, -Float.infinity, scores) } ?? scores
    let ids = argPartition(-allowed, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
    let candidates = takeAlong(allowed, ids, axis: -1)
    var unary = candidates * multiplier
    if let softcap, !capAfterCorrection {
      unary = tanh(unary / softcap) * softcap
      unary = MLX.where(candidates .== -Float.infinity, -Float.infinity, unary)
    }
    let features = projection(hidden)
    let keys = successors[ids]
    return Shortlist(ids: ids, candidates: candidates, unary: unary, features: features, keys: keys)
  }

  private func corrected(_ list: Shortlist, slot: Int, previous: MLXArray) -> MLXArray {
    let state = predecessors[previous] * list.features[0..., slot]
    let edges = (list.keys[0..., slot] * state.expandedDimensions(axis: 1)).sum(axis: -1)
    var scores = list.unary[0..., slot] + edges
    if let softcap, capAfterCorrection {
      let capped = tanh(scores / softcap) * softcap
      scores = MLX.where(list.candidates[0..., slot] .== -Float.infinity, -Float.infinity, capped)
    }
    return scores
  }

  func callAsFunction(
    hidden: MLXArray, logits: MLXArray, anchor: MLXArray, suppress: MLXArray?
  ) -> MLXArray {
    let list = shortlist(hidden: hidden, logits: logits, suppress: suppress)
    var previous = anchor.reshaped(-1)
    var selected = [MLXArray]()
    for slot in 0..<hidden.dim(1) {
      let scores = corrected(list, slot: slot, previous: previous)
      let winner = argMax(scores, axis: -1, keepDims: true)
      previous = takeAlong(list.ids[0..., slot], winner, axis: -1).squeezed(axis: -1)
      selected.append(previous)
    }
    return stacked(selected, axis: 1).asType(.uint32)
  }

  /// The first position uses the actual anchor. Later positions score each possible
  /// token from the preceding shortlist without another call to the draft model.
  func tree(
    hidden: MLXArray, logits: MLXArray, anchor: MLXArray, suppress: MLXArray?, nodeBudget: Int
  ) -> DFlashCandidateTree {
    precondition(hidden.dim(0) == 1 && logits.dim(0) == 1 && anchor.size == 1)
    let depth = min(hidden.dim(1), nodeBudget, DFlashCandidateTree.maximumNodes)
    guard depth > 0 else { return DFlashCandidateTree() }
    let list = shortlist(hidden: hidden, logits: logits, suppress: suppress)
    let root = anchor.reshaped(-1)
    // The released selectors use 16 candidates. Evaluate all their edges together.
    // For wider custom selectors, evaluate only rows that the tree actually visits.
    let table: [Float]?
    if topK <= DFlashCandidateTree.maximumNodes {
      let rows = (0..<depth).map { slot in
        corrected(list, slot: slot, previous: slot == 0 ? root : list.ids[0, slot - 1])
      }
      let scores = concatenated(rows, axis: 0)
      eval(list.ids, scores)
      table = scores.asArray(Float.self)
    } else {
      table = nil
    }
    let ids = list.ids.asArray(Int.self)
    return DFlashCandidateTree(depth: depth, nodeBudget: nodeBudget) { slot, previous in
      let start = slot * topK
      let scores: ArraySlice<Float>
      if let table {
        var row = 0
        if let previous {
          guard let index = ids[(start - topK)..<start].firstIndex(of: previous) else {
            return []
          }
          row = index + 1
        }
        scores = table[(row * topK)..<((row + 1) * topK)]
      } else {
        let token = previous.map { MLXArray([UInt32($0)]) } ?? root
        scores = corrected(list, slot: slot, previous: token).asArray(Float.self)[...]
      }
      return zip(ids[start..<(start + topK)], scores).map { (token: $0, score: $1) }
    }
  }
}
