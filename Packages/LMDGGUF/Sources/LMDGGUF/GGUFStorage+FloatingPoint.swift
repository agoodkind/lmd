//
//  GGUFStorage+FloatingPoint.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CGGMLCodebooks
import Foundation

extension GGUFStorage {
  private enum FPLayout {
    static let bias = 7
    static let bins = 8
    static let subnormalDivisor: Float = 512
    static let signBit: UInt8 = 128
    static let magnitudeMask: UInt8 = 127
    static let fractionBits = 3
    static let fractionMask: UInt8 = 7
    static let smallGroup = 16
    static let fullGroup = 32
    static let dual = 2
    static let nibbleBits = 4
    static let nibble: UInt8 = 15
    static let pairMask: UInt8 = 3
  }

  private enum KBlock {
    static let width = 32
    static let elements = 256
    static let group = 16
    static let pair = 2
    static let nibble: UInt8 = 15
    static let nibbleBits = 4
    static let byteBits = UInt8.bitWidth
    static let pairMask: UInt8 = 3
    static let q2Scale = 80
    static let q2Min = 82
    static let q3Scale = 108
    static let q3Low = 96
    static let q3High = 104
    static let q6Scale = 208
    static let q6Scales = 192
    static let q6Half = 64
    static let q6High = 128
  }

  static func float8(_ bits: UInt8) -> Float {
    let exponentBias = FPLayout.bias
    let magnitude = bits & FPLayout.magnitudeMask
    if magnitude == FPLayout.magnitudeMask { return .nan }
    let exponent = Int(magnitude >> FPLayout.fractionBits)
    let fraction = Float(magnitude & FPLayout.fractionMask)
    let value =
      exponent == 0
      ? fraction / FPLayout.subnormalDivisor
      : Float(
        sign: .plus,
        exponent: exponent - exponentBias,
        significand: 1 + fraction / Float(FPLayout.bins))
    return bits < FPLayout.signBit ? value : -value
  }

  func decodeFourBit<T: BinaryFloatingPoint>(
    _ data: Data, checkCancellation: () throws -> Void
  ) throws -> [T] {
    guard [.iq4NL, .iq4XS, .mxfp4, .nvfp4].contains(self),
      !data.isEmpty, data.count.isMultiple(of: block.bytes)
    else { throw GGUFError("Invalid nonlinear blocks for \(self).") }
    let table = self == .iq4NL || self == .iq4XS ? lmd_iq4 : lmd_fp4
    let groupSize = self == .nvfp4 ? FPLayout.smallGroup : FPLayout.fullGroup
    let count = data.count / block.bytes
    var values = [T](repeating: 0, count: count * block.elements)
    try data.withUnsafeBytes { (input: UnsafeRawBufferPointer) in
      for index in 0..<count {
        if index.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
        let start = index * block.bytes
        let codes = start + block.bytes - block.elements / FPLayout.dual
        for group in 0..<block.elements / groupSize {
          let scale: Float
          switch self {
          case .mxfp4:
            scale = Float(
              sign: .plus, exponent: Int(input[start]) - Int(FPLayout.magnitudeMask), significand: 1
            )
          case .nvfp4:
            let encoded = input[start + group] & FPLayout.magnitudeMask
            scale = encoded == FPLayout.magnitudeMask ? 0 : Self.float8(encoded)
          case .iq4XS:
            let hi =
              (input[start + FPLayout.dual + group / FPLayout.nibbleBits]
                >> (group % FPLayout.nibbleBits * FPLayout.dual)) & FPLayout.pairMask
            let lo =
              (input[start + FPLayout.nibbleBits + group / FPLayout.dual]
                >> (group % FPLayout.dual * FPLayout.nibbleBits)) & FPLayout.nibble
            let factor = Float(
              input.loadUnaligned(fromByteOffset: start, as: Float16.self))
            scale = factor * Float(Int(hi << FPLayout.nibbleBits | lo) - FPLayout.fullGroup)
          default:
            scale = Float(input.loadUnaligned(fromByteOffset: start, as: Float16.self))
          }
          let output = index * block.elements + group * groupSize
          for lane in 0..<groupSize / FPLayout.dual {
            let packed = input[codes + group * (groupSize / FPLayout.dual) + lane]
            values[output + lane] = T(table(Int(packed & FPLayout.nibble)) * scale)
            values[output + groupSize / FPLayout.dual + lane] = T(
              table(Int(packed >> FPLayout.nibbleBits)) * scale)
          }
        }
      }
    }
    return values
  }

  // Each Q2_K and Q3_K group has 16 values. MLX affine groups start at 32.
  func decodeSmallK(
    _ data: Data, checkCancellation: () throws -> Void
  ) throws -> [Float16] {
    guard self == .q2K || self == .q3K, !data.isEmpty, data.count.isMultiple(of: block.bytes) else {
      throw GGUFError("Invalid low-bit blocks for \(self).")
    }
    var values = [Float16](repeating: 0, count: data.count / block.bytes * KBlock.elements)
    try data.withUnsafeBytes { (input: UnsafeRawBufferPointer) in
      for index in 0..<data.count / block.bytes {
        if index.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
        let base = index * block.bytes
        let q2 = self == .q2K
        let factor = Float(
          input.loadUnaligned(
            fromByteOffset: base + (q2 ? KBlock.q2Scale : KBlock.q3Scale), as: Float16.self))
        let minimum =
          q2
          ? Float(input.loadUnaligned(fromByteOffset: base + KBlock.q2Min, as: Float16.self)) : 0
        for group in 0..<KBlock.group {
          let scale: Float
          let bias: Float
          if q2 {
            let parameter = input[base + group]
            scale = factor * Float(parameter & KBlock.nibble)
            bias = -minimum * Float(parameter >> KBlock.nibbleBits)
          } else {
            let low =
              input[base + KBlock.q3Low + group % KBlock.byteBits]
              >> (group / KBlock.byteBits * KBlock.nibbleBits)
            let high =
              input[base + KBlock.q3High + group % KBlock.nibbleBits]
              >> (group / KBlock.nibbleBits * KBlock.pair)
            scale =
              factor
              * Float(
                Int((low & KBlock.nibble) | ((high & KBlock.pairMask) << KBlock.nibbleBits))
                  - KBlock.width)
            bias = 0
          }
          let offset =
            base + (q2 ? KBlock.group : KBlock.width) + group / KBlock.byteBits * KBlock.width
          let shift = group / KBlock.pair % KBlock.nibbleBits * KBlock.pair
          for column in 0..<KBlock.group {
            let lane = group % KBlock.pair * KBlock.group + column
            var code = Int((input[offset + lane] >> shift) & KBlock.pairMask)
            if !q2, input[base + lane] & (1 << (group / KBlock.pair)) == 0 {
              code -= KBlock.nibbleBits
            }
            values[index * KBlock.elements + group * KBlock.group + column] = Float16(
              scale * Float(code) + bias)
          }
        }
      }
    }
    return values
  }

  static func decodeScalars<Value>(
    count: Int, checkCancellation: () throws -> Void, valueAt: (Int) -> Value
  ) rethrows -> [Value] {
    let chunkSize = 65_536
    return try (0..<count).map { index in
      if index.isMultiple(of: chunkSize) { try checkCancellation() }
      return valueAt(index)
    }
  }

  func decodeFloat32(
    _ data: Data, checkCancellation: () throws -> Void
  ) throws -> [Float] {
    guard !data.isEmpty, data.count.isMultiple(of: block.bytes) else {
      throw GGUFError("Invalid blocks for \(self).")
    }
    return try data.withUnsafeBytes { (input: UnsafeRawBufferPointer) in
      let count = data.count / block.bytes
      switch self {
      case .i8:
        return try Self.decodeScalars(count: count, checkCancellation: checkCancellation) { index in
          Float(Int8(bitPattern: input[index]))
        }
      case .i16:
        return try Self.decodeScalars(count: count, checkCancellation: checkCancellation) { index in
          Float(
            input.loadUnaligned(fromByteOffset: index * MemoryLayout<Int16>.size, as: Int16.self))
        }
      case .i32:
        return try Self.decodeScalars(count: count, checkCancellation: checkCancellation) { index in
          Float(
            input.loadUnaligned(fromByteOffset: index * MemoryLayout<Int32>.size, as: Int32.self))
        }
      case .i64:
        return try Self.decodeScalars(count: count, checkCancellation: checkCancellation) { index in
          Float(
            input.loadUnaligned(fromByteOffset: index * MemoryLayout<Int64>.size, as: Int64.self))
        }
      case .f64:
        return try Self.decodeScalars(count: count, checkCancellation: checkCancellation) { index in
          Float(
            input.loadUnaligned(fromByteOffset: index * MemoryLayout<Int64>.size, as: Double.self))
        }
      case .q8K:
        var values = [Float](repeating: 0, count: count * KBlock.elements)
        for index in 0..<count {
          if index.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
          let offset = index * block.bytes
          let scale = input.loadUnaligned(fromByteOffset: offset, as: Float.self)
          for column in 0..<KBlock.elements {
            values[index * KBlock.elements + column] =
              scale * Float(Int8(bitPattern: input[offset + MemoryLayout<Float>.size + column]))
          }
        }
        return values
      default: throw GGUFError("Expected 32-bit conversion for \(self).")
      }
    }
  }

  // Q6_K has independent scales for every 16 values. MLX affine groups start at KBlock.width.
  static func decodeQ6K(
    _ data: Data, checkCancellation: () throws -> Void
  ) throws -> [Float16] {
    guard data.count.isMultiple(of: q6K.block.bytes) else {
      throw GGUFError("Truncated Q6_K block.")
    }
    var result = [Float16](repeating: 0, count: data.count / q6K.block.bytes * KBlock.elements)
    try data.withUnsafeBytes { (input: UnsafeRawBufferPointer) in
      for blockIndex in 0..<data.count / q6K.block.bytes {
        if blockIndex.isMultiple(of: Self.cancellationBlocks) { try checkCancellation() }
        let base = blockIndex * q6K.block.bytes
        let scale = input.loadUnaligned(fromByteOffset: base + KBlock.q6Scale, as: Float16.self)
        for group in 0..<KBlock.group {
          let factor = Float16(Int8(bitPattern: input[base + KBlock.q6Scales + group])) * scale
          let half = group / KBlock.byteBits
          let quadrant = group / KBlock.pair % KBlock.nibbleBits
          for column in 0..<KBlock.group {
            let lane = group % KBlock.pair * KBlock.group + column
            let low = input[
              base + half * KBlock.q6Half + quadrant % KBlock.pair * KBlock.width + lane]
            let high = input[base + KBlock.q6High + half * KBlock.width + lane]
            let nibble = (low >> (quadrant / KBlock.pair * KBlock.nibbleBits)) & KBlock.nibble
            let upper = (high >> (quadrant * KBlock.pair)) & KBlock.pairMask
            let value = Int(nibble | (upper << KBlock.nibbleBits)) - KBlock.width
            result[blockIndex * KBlock.elements + group * KBlock.group + column] =
              Float16(value) * factor
          }
        }
      }
    }
    return result
  }
}
