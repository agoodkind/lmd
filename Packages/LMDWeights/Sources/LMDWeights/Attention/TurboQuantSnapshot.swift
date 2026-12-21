//
//  TurboQuantSnapshot.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

/// Restore only layouts the attention kernels can decode.
public struct TurboQuantSnapshot {
  private static let tokenAxis = 2
  private static let widthAxis = 3
  private static let tensorRank = 4
  private static let rawCount = 2
  private static let rawKeyCount = 3
  public static let packedCount = 4
  private static let calibratedCount = 5
  private static let valueOffset = 2
  private static let affineValueOffset = 3
  private static let scaleOffset = 1
  private static let biasOffset = 2
  private static let widthIndex = 5
  private static let paddedBits = 6
  private static let byteBits = UInt8.bitWidth
  private static let maxWidth = 1_024
  private static let smallGroup = 32
  private static let mediumGroup = 64
  private static let largeGroup = 128
  private static let invalid = AttentionStateError(
    "The TurboQuant snapshot has incompatible dimensions or precision.")

  public let headDimension: Int?
  public let groupSize: Int?

  public static func supports(width: Int) -> Bool {
    (1...maxWidth).contains(width)
  }

  public init(
    state: [MLXArray],
    metadata: [String],
    keyBits: Int,
    valueBits: Int,
    affine: Bool,
    rawGroupSize: (Int) -> Int?
  ) throws(AttentionStateError) {
    guard metadata.count >= Self.widthIndex, let count = Int(metadata[0]), count >= 0 else {
      throw Self.invalid
    }
    if state.isEmpty, count == 0 {
      headDimension = nil
      groupSize = nil
      return
    }
    guard let first = state.first, first.ndim == Self.tensorRank,
      first.dim(Self.tokenAxis) == count, first.dim(0) > 0, first.dim(1) > 0
    else { throw Self.invalid }
    let width = try Self.width(
      of: first,
      stored: metadata.dropFirst(Self.widthIndex).first,
      keyBits: keyBits,
      raw: state.count == Self.rawCount,
      padded: keyBits == Self.paddedBits || (keyBits == Self.byteBits && !affine)
        || valueBits == Self.paddedBits || valueBits == Self.byteBits)
    let shape = Array(first.shape.prefix(Self.widthAxis))
    if state.count == Self.rawCount {
      guard first.shape == state[1].shape, first.dim(-1) == width, first.dtype.isFloatingPoint,
        state[1].dtype.isFloatingPoint
      else { throw Self.invalid }
      headDimension = nil
      groupSize = affine ? rawGroupSize(width) : nil
      guard !affine || groupSize != nil else { throw Self.invalid }
      return
    }
    headDimension = width
    if affine {
      groupSize = try Self.affineGroupSize(state, shape: shape, width: width, valueBits: valueBits)
      return
    }
    groupSize = nil
    if keyBits == 0 {
      guard state.count == Self.rawKeyCount, first.dtype.isFloatingPoint, first.dim(-1) == width,
        Self.packed(state, at: 1, shape: shape, width: width, bits: valueBits)
      else { throw Self.invalid }
    } else {
      guard
        Self.acceptsPacked(
          state, shape: shape, width: width, keyBits: keyBits, valueBits: valueBits)
      else { throw Self.invalid }
    }
  }

  /// Legacy rows can omit the width only when the packed word count determines it.
  private static func width(
    of first: MLXArray,
    stored: String?,
    keyBits: Int,
    raw: Bool,
    padded: Bool
  ) throws(AttentionStateError) -> Int {
    let width: Int
    if let stored, stored != "None" {
      guard let declared = Int(stored) else { throw invalid }
      width = declared
    } else if raw {
      width = first.dim(-1)
    } else {
      guard !padded else { throw invalid }
      if keyBits == 0 {
        width = first.dim(-1)
      } else {
        let rowBits = first.dim(-1) * UInt32.bitWidth
        guard keyBits > 0, rowBits.isMultiple(of: keyBits) else { throw invalid }
        width = rowBits / keyBits
      }
    }
    guard supports(width: width) else { throw invalid }
    return width
  }

  private static func affineGroupSize(
    _ state: [MLXArray],
    shape: [Int],
    width: Int,
    valueBits: Int
  ) throws(AttentionStateError) -> Int {
    guard state.count == calibratedCount, state[0].dtype == .uint32,
      state[0].dim(widthAxis) * MemoryLayout<UInt32>.size == width,
      state[scaleOffset].ndim == tensorRank,
      state[scaleOffset].dtype.isFloatingPoint,
      state[biasOffset].shape == state[scaleOffset].shape,
      state[biasOffset].dtype == state[scaleOffset].dtype,
      packed(state, at: affineValueOffset, shape: shape, width: width, bits: valueBits)
    else { throw invalid }
    let groups = state[scaleOffset].dim(widthAxis)
    guard groups > 0, state[scaleOffset].shape == shape + [groups],
      width.isMultiple(of: groups), [smallGroup, mediumGroup, largeGroup].contains(width / groups)
    else { throw invalid }
    return width / groups
  }

  public static func acceptsPacked(
    _ state: [MLXArray],
    shape: [Int],
    width: Int,
    keyBits: Int,
    valueBits: Int
  ) -> Bool {
    guard supports(width: width), state.count == packedCount || state.count == calibratedCount,
      packed(state, at: 0, shape: shape, width: width, bits: keyBits),
      packed(state, at: valueOffset, shape: shape, width: width, bits: valueBits)
    else { return false }
    return state.count == packedCount
      || (state[packedCount].shape == [width] && state[packedCount].dtype == .float32)
  }

  private static func packed(
    _ state: [MLXArray],
    at index: Int,
    shape: [Int],
    width: Int,
    bits: Int
  ) -> Bool {
    guard (1...byteBits).contains(bits) else { return false }
    let words = (width * bits + UInt32.bitWidth - 1) / UInt32.bitWidth
    return state[index].dtype == .uint32 && state[index].shape == shape + [words]
      && state[index + 1].dtype == .float32 && state[index + 1].shape == shape
  }
}
