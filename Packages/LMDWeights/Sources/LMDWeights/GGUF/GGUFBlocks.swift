//
//  GGUFBlocks.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX

enum GGUFBlocks {
  static let batch = 16_384
  static let groupSize = 32
  static let elements = 256

  private static let nibble = 4
  private static let lowMask = 15
  private static let half = 2
  private static let quarter = 4
  private static let halfBytes = 128
  private static let byteGroups = 8
  private static let groupAxis = 2
  private static let wordGroups = 16

  static func affine(_ input: MLXArray, fourBit: Bool) -> [MLXArray] {
    let blocks = input.dim(0)
    let firstOffset = 4
    let secondOffset = 8
    let upperOffset = 12
    let header = 16
    let factors = contiguous(input[0..., 0..<firstOffset]).view(dtype: .float16)
    let first = input[0..., firstOffset..<secondOffset]
    let second = input[0..., secondOffset..<upperOffset]
    let upper = input[0..., upperOffset..<header]
    let sixBits = 6
    let scaleMask = 63
    let highMultipliers = (upper & lowMask) | ((first >> sixBits) << nibble)
    let highMinima = (upper >> nibble) | ((second >> sixBits) << nibble)
    let multipliers = concatenated([first & scaleMask, highMultipliers], axis: 1)
    let minima = concatenated([second & scaleMask, highMinima], axis: 1)
    let scales = factors[0..., 0..<1] * multipliers.asType(.float16)
    let biases = -factors[0..., 1..<half] * minima.asType(.float16)
    let codes: MLXArray
    if fourBit {
      let highMask = 240
      let pairs = input[0..., header...].reshaped(blocks, quarter, wordGroups, half)
      let even = pairs[.ellipsis, 0]
      let odd = pairs[.ellipsis, 1]
      let low = (even & lowMask) | (odd << nibble)
      let high = (even >> nibble) | (odd & highMask)
      codes = stacked([low, high], axis: groupAxis).reshaped(blocks, halfBytes)
    } else {
      let start = header + groupSize
      let pairs = input[0..., start...].reshaped(blocks, quarter, groupSize)
      let low = stacked([pairs & lowMask, pairs >> nibble], axis: groupAxis)
        .reshaped(blocks, byteGroups, groupSize)
      let shifts = MLXArray((0..<byteGroups).map(UInt8.init), [1, byteGroups, 1])
      let high = (input[0..., header..<start].reshaped(blocks, 1, groupSize) >> shifts) & 1
      codes = (low | (high << nibble)).reshaped(blocks, elements)
    }
    return [contiguous(codes).view(dtype: .uint32), scales, biases]
  }

  static func sixBit(_ input: MLXArray) -> MLXArray {
    let blocks = input.dim(0)
    let scaleStart = 208
    let scaleEnd = 210
    let groupsStart = 192
    let pairsPerHalf = 64
    let highMask = 3
    let shifts = (0..<quarter).map { UInt8($0 * half) }
    let scale = contiguous(input[0..., scaleStart..<scaleEnd]).view(dtype: .float16)
    let groups = input[0..., groupsStart..<scaleStart].view(dtype: .int8).asType(.float16)
    let factors = (groups * scale).reshaped(blocks, wordGroups, 1)
    let pairs = input[0..., 0..<halfBytes].reshaped(blocks, half, pairsPerHalf)
    let low = stacked([pairs & lowMask, pairs >> nibble], axis: groupAxis)
      .reshaped(blocks, half, quarter, groupSize)
    let offsets = MLXArray(shifts, [1, 1, quarter, 1])
    let high =
      (input[0..., halfBytes..<groupsStart].reshaped(blocks, half, 1, groupSize) >> offsets)
      & highMask
    let codes =
      (low | (high << nibble)).reshaped(blocks, wordGroups, wordGroups).asType(.float16) - groupSize
    return (codes * factors).reshaped(blocks, elements)
  }
}
