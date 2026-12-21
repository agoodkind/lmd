//
//  GGUFStorage+Affine.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

extension GGUFStorage {
  // A 32-value MLX affine group occupies four bytes for each bit of precision.
  private enum Group {
    static let width = 32
    static let quarter = 8
    static let half = 16
    static let nibblesPerByte = 2
    static let pairsPerByte = 4
    static let pairBits = 2
    static let nibbleBits = 4
    static let byteBits = UInt8.bitWidth
    static let nibble: UInt8 = 0x0F
    static let highNibble: UInt8 = 0xF0
    static let pair: UInt8 = 0x03
    static let sign: UInt8 = 0x80
    static let scaleBytes = MemoryLayout<Float16>.size
  }

  func repack(_ data: Data, checkCancellation: () throws -> Void) throws -> Affine {
    guard let bits = affineBits, !data.isEmpty, data.count.isMultiple(of: block.bytes) else {
      throw GGUFError("Invalid affine blocks for \(self).")
    }
    let groupsPerBlock = block.elements / Group.width
    let groups = data.count / block.bytes * groupsPerBlock
    var result = Affine(
      bits: bits,
      bytes: .init(repeating: 0, count: groups * bits * Group.pairsPerByte),
      scales: .init(repeating: 0, count: groups),
      biases: .init(repeating: 0, count: groups))
    try data.withUnsafeBytes { (input: UnsafeRawBufferPointer) in
      for group in 0..<groups {
        if group.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
        let sub = group % groupsPerBlock
        let base = group / groupsPerBlock * block.bytes
        if bits == Group.pairBits {
          let scaleOffset =
            self == .tq1Zero || self == .tq2Zero ? block.bytes - Group.scaleBytes : 0
          let unit = input.loadUnaligned(fromByteOffset: base + scaleOffset, as: Float16.self)
          result.scales[group] = unit
          result.biases[group] = -unit
          for lane in 0..<Group.width {
            let value = try twoBitCode(input, base: base, index: sub * Group.width + lane)
            let offset = group * Group.quarter + lane / Group.pairsPerByte
            result.bytes[offset] |= value << (Group.pairBits * (lane % Group.pairsPerByte))
          }
        } else if self == .q4K || self == .q5K {
          repackK(input, base: base, group: group, sub: sub, result: &result)
        } else {
          repackGroup(input, base: base, group: group, result: &result)
        }
      }
    }
    return result
  }

  private func repackGroup(
    _ input: UnsafeRawBufferPointer, base: Int, group: Int, result: inout Affine
  ) {
    let scale = input.loadUnaligned(fromByteOffset: base, as: Float16.self)
    result.scales[group] = scale
    let offset = base + block.bytes - Group.half
    if self == .q8Zero || self == .q8One {
      let center: Float16 = -128
      result.biases[group] = center * scale
      let start = base + block.bytes - Group.width
      for lane in 0..<Group.width {
        result.bytes[group * Group.width + lane] = input[start + lane] ^ Group.sign
      }
    } else if self == .q5Zero || self == .q5One {
      result.biases[group] =
        self == .q5Zero
        ? -Float16(Group.half) * scale
        : input.loadUnaligned(fromByteOffset: base + Group.scaleBytes, as: Float16.self)
      let highStart = offset - MemoryLayout<UInt32>.size
      for lane in 0..<Group.width {
        let low = input[offset + lane % Group.half] >> (lane / Group.half * Group.nibbleBits)
        let high = input[highStart + lane / Group.byteBits] >> (lane % Group.byteBits)
        result.bytes[group * Group.width + lane] =
          (low & Group.nibble) | ((high & 1) << Group.nibbleBits)
      }
    } else {
      result.biases[group] =
        self == .q4Zero
        ? -Float16(Group.quarter) * scale
        : input.loadUnaligned(fromByteOffset: base + Group.scaleBytes, as: Float16.self)
      for lane in 0..<Group.quarter {
        let index = offset + lane * Group.nibblesPerByte
        let low = input[index]
        let high = input[index + 1]
        let target = group * Group.half + lane
        result.bytes[target] = (low & Group.nibble) | (high << Group.nibbleBits)
        result.bytes[target + Group.quarter] = (low >> Group.nibbleBits) | (high & Group.highNibble)
      }
    }
  }

  private func repackK(
    _ input: UnsafeRawBufferPointer, base: Int, group: Int, sub: Int, result: inout Affine
  ) {
    let scale = input.loadUnaligned(fromByteOffset: base, as: Float16.self)
    let minimum = input.loadUnaligned(fromByteOffset: base + Group.scaleBytes, as: Float16.self)
    let planeBytes = 4
    let scaleBits = 6
    let scaleMask: UInt8 = 63
    let first = base + planeBytes + sub % planeBytes
    let scalePlane = input[first]
    let biasPlane = input[first + planeBytes]
    let combined = input[first + planeBytes + planeBytes]
    let multiplier =
      sub < planeBytes
      ? scalePlane & scaleMask
      : (combined & Group.nibble) | ((scalePlane >> scaleBits) << Group.nibbleBits)
    let bias =
      sub < planeBytes
      ? biasPlane & scaleMask
      : (combined >> Group.nibbleBits) | ((biasPlane >> scaleBits) << Group.nibbleBits)
    result.scales[group] = scale * Float16(multiplier)
    result.biases[group] = -minimum * Float16(bias)
    let lowBytes = 128
    let highOffset = 16
    let offset = base + block.bytes - lowBytes + sub / Group.nibblesPerByte * Group.width
    let shift = sub % Group.nibblesPerByte * Group.nibbleBits
    for lane in 0..<Group.width {
      let nibble = (input[offset + lane] >> shift) & Group.nibble
      if self == .q5K {
        let high = (input[base + highOffset + lane] >> sub) & 1
        result.bytes[group * Group.width + lane] = nibble | (high << Group.nibbleBits)
      } else {
        let index = group * Group.half + lane / Group.nibblesPerByte
        result.bytes[index] |= nibble << (lane % Group.nibblesPerByte * Group.nibbleBits)
      }
    }
  }

  private func twoBitCode(_ bytes: UnsafeRawBufferPointer, base: Int, index: Int) throws -> UInt8 {
    let plane = 128
    switch self {
    case .q1Zero:
      let byte = bytes[base + Group.scaleBytes + index / Group.byteBits]
      return ((byte >> (index % Group.byteBits)) & 1) << 1
    case .q2Zero, .pq2Zero:
      let byte = bytes[base + Group.scaleBytes + index / Group.pairsPerByte]
      return (byte >> (index % Group.pairsPerByte * Group.pairBits)) & Group.pair
    case .tq2Zero:
      let byte = bytes[base + index / plane * Group.width + index % Group.width]
      return (byte >> (index / Group.width % Group.pairsPerByte * Group.pairBits)) & Group.pair
    case .tq1Zero:
      // The first 240 trits occupy five planes, the final 16 occupy four.
      let middle = 160
      let tail = 240
      let planes = 5
      let start = index < middle ? 0 : (index < tail ? middle : tail)
      let lanes = start == 0 ? Group.width : (start == middle ? Group.half : Group.pairsPerByte)
      let position = index - start
      let code = bytes[base + start / planes + position % lanes]
      let radix: UInt8 = 3
      var multiplier: UInt8 = 1
      for _ in 0..<(position / lanes) { multiplier *= radix }
      return UInt8((UInt16(code &* multiplier) * UInt16(radix)) >> Group.byteBits)
    default:
      throw GGUFError("Expected two-bit affine data.")
    }
  }
}
