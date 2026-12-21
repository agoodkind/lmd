//
//  GGUFStorage+LayoutIQ.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CGGMLCodebooks
import Foundation

// Each IQ superblock contains 32 eight-value groups.
extension GGUFStorage {
  private struct Vector {
    let grid: UInt64
    let scale: Float
    var signs: UInt8 = 0
    var delta: Float = 0
  }

  private enum LayoutIQ {
    static let lanes = 8
    static let columns = 4
    static let groups = 32
    static let half = MemoryLayout<Float16>.size
    static let signBits = 7
    static let scaleShift = 28
    static let rowBytes = 8
    static let shortRow = 4
    static let fourBits = 4
    static let threeBits = 3
    static let pairs = 2
    static let wordBits = UInt32.bitWidth
    static let scaleWords = 4
    static let halfStep: Float = 0.5
    static let quarter: Float = 0.25
    static let eighth: Float = 0.125
    static let iq1MScales = 48
    static let iq1SHigh = 34
    static let iq2XXSHigh = 6
    static let iq2High = 66
    static let iq2Scales = 74
    static let iq3Scales = 106
    static let nibble: UInt8 = 0x0F
    static let highBits: UInt8 = 0x07
    static let deltaSign: UInt8 = 0x08
    static let vectorMask: UInt16 = 0x1FF
    static let vectorBits = 9
    static let scaleBits: UInt16 = 7
  }

  func decodeIQ(
    _ data: Data, checkCancellation: () throws -> Void
  ) throws -> [Float16] {
    let layout = block
    guard !data.isEmpty, data.count.isMultiple(of: layout.bytes) else {
      throw GGUFError("Incomplete \(self) block.")
    }
    let count = data.count / layout.bytes
    var output = [Float16](repeating: 0, count: count * layout.elements)
    try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
      for index in 0..<count {
        if index.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
        let start = index * layout.bytes
        let raw = UnsafeRawBufferPointer(rebasing: bytes[start..<start + layout.bytes])
        let scale = blockScale(raw)
        for group in 0..<LayoutIQ.groups {
          let vector = try decodeVector(raw, group: group, scale: scale)
          let first = index * layout.elements + group * LayoutIQ.lanes
          for lane in 0..<LayoutIQ.lanes {
            let byte = UInt8(truncatingIfNeeded: vector.grid >> (lane * UInt8.bitWidth))
            let signed = Float(Int8(bitPattern: byte)) + vector.delta
            let value = vector.scale * signed
            output[first + lane] = Float16(vector.signs & (1 << lane) == 0 ? value : -value)
          }
        }
      }
    }
    return output
  }

  private func blockScale(_ raw: UnsafeRawBufferPointer) -> Float {
    if self == .iq1M {
      // The high nibble of each 16-bit group-scale word contributes four FP16 bits.
      var bits: UInt16 = 0
      for word in 0..<LayoutIQ.scaleWords {
        let index = LayoutIQ.iq1MScales + 1 + word * LayoutIQ.half
        bits |= UInt16(raw[index] >> LayoutIQ.fourBits) << (LayoutIQ.fourBits * word)
      }
      return Float(Float16(bitPattern: bits))
    }
    return Float(raw.loadUnaligned(as: Float16.self))
  }

  private static func signs(_ code: UInt8) -> UInt8 {
    // The eighth sign gives the group even parity.
    let seven = code & (UInt8.max >> 1)
    return seven | UInt8((seven.nonzeroBitCount % LayoutIQ.pairs) << LayoutIQ.signBits)
  }

  private func oneBitVector(_ raw: UnsafeRawBufferPointer, group: Int, scale: Float) -> Vector {
    if self == .iq1S {
      let offset = LayoutIQ.iq1SHigh + group / LayoutIQ.columns * LayoutIQ.half
      let word = raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
      let high = Int((word >> (group % LayoutIQ.columns * LayoutIQ.threeBits)) & LayoutIQ.scaleBits)
      let code = Int(raw[LayoutIQ.half + group]) | (high << UInt8.bitWidth)
      let shift = LayoutIQ.columns * LayoutIQ.threeBits
      let multiplier = LayoutIQ.pairs * Int((word >> shift) & LayoutIQ.scaleBits) + 1
      let sign: UInt16 = 0x8000
      return Vector(
        grid: lmd_iq1s(code),
        scale: scale * Float(multiplier),
        delta: word & sign == 0 ? LayoutIQ.eighth : -LayoutIQ.eighth)
    }
    let high =
      raw[LayoutIQ.groups + group / LayoutIQ.pairs] >> (group % LayoutIQ.pairs * LayoutIQ.fourBits)
    let code = Int(raw[group]) | (Int(high & LayoutIQ.highBits) << UInt8.bitWidth)
    let offset = LayoutIQ.iq1MScales + group / LayoutIQ.lanes * LayoutIQ.half
    let word = raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
    let digit =
      (word >> (group / LayoutIQ.pairs % LayoutIQ.columns * LayoutIQ.threeBits))
      & LayoutIQ.scaleBits
    return Vector(
      grid: lmd_iq1s(code),
      scale: scale * Float(UInt16(LayoutIQ.pairs) * digit + 1),
      delta: high & LayoutIQ.deltaSign == 0 ? LayoutIQ.eighth : -LayoutIQ.eighth)
  }

  private func decodeVector(_ raw: UnsafeRawBufferPointer, group: Int, scale: Float) throws
    -> Vector
  {
    let row = group / LayoutIQ.columns
    let column = group % LayoutIQ.columns
    switch self {
    case .iq1S, .iq1M:
      return oneBitVector(raw, group: group, scale: scale)
    case .iq2XXS, .iq3XXS:
      let offset =
        self == .iq2XXS
        ? LayoutIQ.iq2XXSHigh + row * LayoutIQ.rowBytes : LayoutIQ.iq2High + row * LayoutIQ.shortRow
      let word = raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
      let mask = Self.signs(UInt8(truncatingIfNeeded: word >> (LayoutIQ.signBits * column)))
      let factor = scale * (Float(word >> LayoutIQ.scaleShift) + LayoutIQ.halfStep)
      if self == .iq2XXS {
        let code = Int(raw[LayoutIQ.half + row * LayoutIQ.rowBytes + column])
        return Vector(grid: lmd_iq2xxs(code), scale: factor * LayoutIQ.quarter, signs: mask)
      }
      let index = LayoutIQ.half + group * LayoutIQ.pairs
      let lower = lmd_iq3xxs(Int(raw[index]))
      let upper = lmd_iq3xxs(Int(raw[index + 1]))
      return Vector(
        grid: UInt64(lower) | (UInt64(upper) << LayoutIQ.wordBits),
        scale: factor * LayoutIQ.halfStep,
        signs: mask)
    case .iq2XS, .iq2S:
      let offset = self == .iq2XS ? LayoutIQ.iq2High : LayoutIQ.iq2Scales
      let digit =
        (raw[offset + row] >> (column / LayoutIQ.pairs * LayoutIQ.fourBits)) & LayoutIQ.nibble
      let factor = scale * (LayoutIQ.halfStep + Float(digit)) * LayoutIQ.quarter
      if self == .iq2XS {
        let word = raw.loadUnaligned(
          fromByteOffset: LayoutIQ.half + group * LayoutIQ.half, as: UInt16.self)
        let code = Int(word & LayoutIQ.vectorMask)
        return Vector(
          grid: lmd_iq2xs(code),
          scale: factor,
          signs: Self.signs(UInt8(word >> LayoutIQ.vectorBits)))
      }
      let highMask: UInt8 = 3
      let high = Int((raw[LayoutIQ.iq2High + row] >> (LayoutIQ.pairs * column)) & highMask)
      let code = Int(raw[LayoutIQ.half + group]) | (high << UInt8.bitWidth)
      return Vector(grid: lmd_iq2s(code), scale: factor, signs: raw[LayoutIQ.iq1SHigh + group])
    case .iq3S:
      let digit =
        (raw[LayoutIQ.iq3Scales + row / LayoutIQ.pairs]
          >> (row % LayoutIQ.pairs * LayoutIQ.fourBits)) & LayoutIQ.nibble
      let high = raw[LayoutIQ.iq2High + row] >> (LayoutIQ.pairs * column)
      let index = LayoutIQ.half + group * LayoutIQ.pairs
      let lower = Int(raw[index]) | (Int(high & 1) << UInt8.bitWidth)
      let upper = Int(raw[index + 1]) | (Int((high >> 1) & 1) << UInt8.bitWidth)
      return Vector(
        grid: UInt64(lmd_iq3s(lower)) | (UInt64(lmd_iq3s(upper)) << LayoutIQ.wordBits),
        scale: scale * Float(UInt8(LayoutIQ.pairs) * digit + 1),
        signs: raw[LayoutIQ.iq2Scales + group])
    default:
      throw GGUFError("Expected an IQ1, IQ2 or IQ3 tensor.")
    }
  }
}
