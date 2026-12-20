//
//  PromptCacheDisk+Record.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLLM
import MLXLMCommon

extension PromptCacheDisk {
  enum Recurrent: String {
    case mamba
    case qwen4 = "qwen4:2"
    case qwen4PLE = "qwen4:4"

    private static let standardSlots = 2
    private static let extendedSlots = 4
    private static let metadataFields = 2
    private static let historyRank = 3
    private static let deltaRank = 4
    private static let tokenRank = 2
    private static let historyWidthAxis = 2
    private static let extendedHistory = 2
    private static let tokenIDs = 3

    var slots: Int { self == .qwen4PLE ? Self.extendedSlots : Self.standardSlots }

    // ArraysCache lists the allocated slots even on a fresh, empty model.
    init?(qwen4 cache: Qwen4RecurrentCache) {
      let metadata = cache.metaState
      guard !cache.isArmed, metadata.count == Self.metadataFields else { return nil }
      switch metadata[0] {
      case "2": self = .qwen4
      case "4": self = .qwen4PLE
      default: return nil
      }
      guard metadata[1].isEmpty || accepts(metadata: metadata) else { return nil }
    }

    func accepts(metadata: [String]) -> Bool {
      switch self {
      case .mamba: return true  // Older snapshots predate slot metadata.
      case .qwen4: return metadata == ["2", "0,1"]
      case .qwen4PLE: return metadata == ["4", "0,1,2,3"]
      }
    }

    func accepts(state: [MLXArray], precision: RecurrentStatePrecision) -> Bool {
      guard state.count == slots else { return false }
      if self == .mamba, precision == .fp32 {
        // Older exact snapshots also include state-space models with rank-three state.
        return state[1].ndim != Self.deltaRank || state[1].dtype != .bfloat16
      }
      // A unit convolution kernel has an empty history along axis 1.
      func history(_ value: MLXArray) -> Bool {
        value.ndim == Self.historyRank && value.dim(0) == 1 && value.dim(Self.historyWidthAxis) > 0
          && [.float16, .bfloat16, .float32].contains(value.dtype)
      }
      let delta = state[1]
      guard history(state[0]), delta.ndim == Self.deltaRank, delta.dim(0) == 1,
        delta.shape.allSatisfy({ $0 > 0 }), delta.dtype == precision.dtype
      else { return false }
      if self != .qwen4PLE { return true }
      let ids = state[Self.tokenIDs]
      return history(state[Self.extendedHistory]) && ids.ndim == Self.tokenRank && ids.dim(0) == 1
        && ids.dim(1) > 0 && ids.dtype.isInteger
    }
  }

  struct Record: Codable {
    private static let attentionFields = 3
    private static let ringOffsetIndex = 3
    private static let minimumMTPPrefix = 2

    let fingerprint: String
    let saltDigest: String?
    let tokens: [Int]
    let classes: [String]
    let metadata: [[String]]
    let checkpoints: [Int]
    var lostPositions: [Int]?
    var visionDelta: Int?
    var replyStart: Int?
    // Missing in the original single-file format.
    var blocks: [String]?
    // Older block snapshots stack two matching tensors per simple attention layer.
    var blockGroupsV1: [[String]]?
    var recurrentLayout: RecurrentSnapshot.Layout?
    var stateFormat: RecurrentStatePrecision?

    // Slot one is the delta state. Keep convolution histories, token IDs and attention tensors exact.
    var recurrentKeys: [String] {
      classes.indices.flatMap { index -> [String] in
        guard Recurrent(rawValue: classes[index]) != nil else { return [] }
        let key = "\(index).1"
        return [key] + checkpoints.map { "\($0).\(key)" }
      }
    }

    var requiresFeatures: Bool { saltDigest?.hasPrefix("dflash2:") == true }
    var requiresNativeMTP: Bool { saltDigest?.hasPrefix(NativeMTPPromptState.scopePrefix) == true }

    private func validStoredAttention(_ index: Int) -> Bool {
      guard metadata.indices.contains(index), metadata[index].count == Self.attentionFields,
        metadata[index][0] == String(tokens.count)
      else { return false }
      let geometry = metadata[index].dropFirst().joined(separator: ":")
      guard
        let format = AttentionCacheFormat.allCases.first(where: { candidate in
          classes[index] == candidate.promptPrefix + geometry
        })
      else { return false }
      if requiresFeatures || format == .nvfp4 {
        return classes.indices.contains(index + 1) && classes[index + 1] == "simple"
      }
      return true
    }

    func validFeatureShape(_ shape: [Int]) -> Bool {
      guard let match = saltDigest?.wholeMatch(of: #/dflash2:([1-9][0-9]*):[a-fA-F0-9]{64}/#),
        let width = Int32(match.1), !tokens.isEmpty, shape == [1, tokens.count, Int(width)],
        blocks == nil, visionDelta == nil, !classes.isEmpty, metadata.count == classes.count
      else { return false }
      return classes.indices.allSatisfy { index in
        if classes[index] == "simple" { return metadata[index] == [""] }
        if validStoredAttention(index) { return true }
        guard let kind = Recurrent(rawValue: classes[index]), kind != .mamba else { return false }
        return kind.accepts(metadata: metadata[index])
      }
    }

    func acceptsFeatures(_ tensor: MLXArray?) -> Bool {
      guard let tensor else { return !requiresFeatures }
      return validFeatureShape(tensor.shape)
        && [.float16, .bfloat16, .float32].contains(tensor.dtype)
    }

    func validPositions(_ positions: [Int]) -> Bool {
      var previous = 0
      for position in positions {
        guard position > previous, position < tokens.count else { return false }
        previous = position
      }
      return true
    }

    var validBoundaries: Bool {
      if requiresNativeMTP {
        return (Self.minimumMTPPrefix...NativeMTPPromptState.maximumPrefix).contains(tokens.count)
          && !classes.isEmpty
          && classes.indices.allSatisfy { index in
            classes[index] == "simple" || validStoredAttention(index)
          }
          && checkpoints.isEmpty && lostPositions == nil && replyStart == nil
          && blocks == nil && visionDelta == nil && (stateFormat ?? .fp32) == .fp32
      }
      guard validPositions(checkpoints) else { return false }
      if let lostPositions {
        guard validPositions(lostPositions), Set(checkpoints).isDisjoint(with: lostPositions)
        else { return false }
      }
      guard let start = replyStart else { return true }
      guard start > 0, start < tokens.count, tokens.count.isMultiple(of: ReplyCheckpoint.pageSize),
        classes.indices.allSatisfy({ index in
          classes[index] == "simple" || Recurrent(rawValue: classes[index]) != nil
            || validStoredAttention(index)
        })
      else { return false }
      if classes.contains(where: { Recurrent(rawValue: $0) != nil }) {
        return checkpoints.last == start && (lostPositions?.last ?? 0) < start
      }
      // DFlash2 needs the target's recurrent state at the original prompt boundary.
      return !requiresFeatures && checkpoints.isEmpty && lostPositions == nil
    }

    func restorablePrefix(_ shared: Int) -> Int {
      guard shared < tokens.count, classes.contains(where: { Recurrent(rawValue: $0) != nil })
      else { return shared }
      // A wrapped attention ring cannot rewind to an earlier recurrent checkpoint.
      for index in classes.indices where classes[index] == "rotating" {
        guard metadata.indices.contains(index), metadata[index].count > Self.ringOffsetIndex,
          let capacity = Int(metadata[index][1]),
          let offset = Int(metadata[index][Self.ringOffsetIndex]),
          offset < capacity
        else { return 0 }
      }
      return checkpoints.last { $0 <= shared } ?? 0
    }

    func validRecurrentState(_ states: [[MLXArray]], checkpoints: [RecurrentCheckpoint]) -> Bool {
      guard states.count == classes.count, metadata.count == classes.count,
        validBoundaries
      else { return false }
      var recurrentCount = 0
      for index in classes.indices {
        guard let kind = Recurrent(rawValue: classes[index]) else { continue }
        recurrentCount += 1
        let end = states[index]
        guard kind.accepts(metadata: metadata[index]),
          kind.accepts(state: end, precision: stateFormat ?? .fp32)
        else { return false }
        for checkpoint in checkpoints {
          guard let tensors = checkpoint.layers[index], tensors.count == end.count,
            zip(tensors, end).allSatisfy({ saved, current in
              saved.shape == current.shape && saved.dtype == current.dtype
            })
          else { return false }
        }
      }
      return checkpoints.isEmpty
        || (recurrentCount > 0
          && checkpoints.allSatisfy { $0.layers.count == recurrentCount })
    }
  }
}
