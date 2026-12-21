//
//  GGUFStorage.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFError: LocalizedError, CustomStringConvertible {
  public let description: String
  public var errorDescription: String? { description }

  public init(_ reason: String) { description = "GGUF: \(reason)" }
}

// MARK: - GGUFStorage

/// GGML storage identifiers and encoded and decoded dimensions for a tensor.
public enum GGUFStorage: UInt32, Sendable {
  case bf16 = 30
  case e4m3 = 43
  case f16 = 1
  case f32 = 0
  case f64 = 28
  case i16 = 25
  case i32 = 26
  case i64 = 27
  case i8 = 24
  case iq1M = 29
  case iq1S = 19
  case iq2S = 22
  case iq2XS = 17
  case iq2XXS = 16
  case iq3S = 21
  case iq3XXS = 18
  case iq4NL = 20
  case iq4XS = 23
  case mxfp4 = 39
  case nvfp4 = 40
  case pq2Zero = 142
  case q1Zero = 41
  case q2K = 10
  case q2Zero = 42
  case q3K = 11
  case q4K = 12
  case q4One = 3
  case q4Zero = 2
  case q5K = 13
  case q5One = 7
  case q5Zero = 6
  case q6K = 14
  case q8K = 15
  case q8One = 9
  case q8Zero = 8
  case tq1Zero = 34
  case tq2Zero = 35

  private enum Layout {
    static let affineGroup = 32
    static let doubleGroup = 64
    static let halfBlock = 128
    static let superBlock = 256
    static let i8Bytes = 1
    static let i16Bytes = 2
    static let i32Bytes = 4
    static let i64Bytes = 8
    static let q4ZeroBytes = 18
    static let q4OneBytes = 20
    static let q5ZeroBytes = 22
    static let q5OneBytes = 24
    static let q8ZeroBytes = 34
    static let q8OneBytes = 36
    static let q2KBytes = 84
    static let q3KBytes = 110
    static let q4KBytes = 144
    static let q5KBytes = 176
    static let q6KBytes = 210
    static let q8KBytes = 292
    static let iq1SBytes = 50
    static let iq1MBytes = 56
    static let iq2XXSBytes = 66
    static let iq2XSBytes = 74
    static let iq2SBytes = 82
    static let iq3XXSBytes = 98
    static let iq3SBytes = 110
    static let iq4NLBytes = 18
    static let iq4XSBytes = 136
    static let tq1ZeroBytes = 54
    static let tq2ZeroBytes = 66
    static let mxfp4Bytes = 17
    static let nvfp4Bytes = 36
    static let q1ZeroBytes = 18
    static let q2ZeroBytes = 18
    static let pq2ZeroBytes = 34
  }

  public var block: (elements: Int, bytes: Int) {
    switch self {
    case .i8, .e4m3: (1, Layout.i8Bytes)
    case .i16, .f16, .bf16: (1, Layout.i16Bytes)
    case .i32, .f32: (1, Layout.i32Bytes)
    case .i64, .f64: (1, Layout.i64Bytes)
    case .q4Zero: (Layout.affineGroup, Layout.q4ZeroBytes)
    case .q4One: (Layout.affineGroup, Layout.q4OneBytes)
    case .q5Zero: (Layout.affineGroup, Layout.q5ZeroBytes)
    case .q5One: (Layout.affineGroup, Layout.q5OneBytes)
    case .q8Zero: (Layout.affineGroup, Layout.q8ZeroBytes)
    case .q8One: (Layout.affineGroup, Layout.q8OneBytes)
    case .q2K: (Layout.superBlock, Layout.q2KBytes)
    case .q3K: (Layout.superBlock, Layout.q3KBytes)
    case .q4K: (Layout.superBlock, Layout.q4KBytes)
    case .q5K: (Layout.superBlock, Layout.q5KBytes)
    case .q6K: (Layout.superBlock, Layout.q6KBytes)
    case .q8K: (Layout.superBlock, Layout.q8KBytes)
    case .iq1S: (Layout.superBlock, Layout.iq1SBytes)
    case .iq1M: (Layout.superBlock, Layout.iq1MBytes)
    case .iq2XXS: (Layout.superBlock, Layout.iq2XXSBytes)
    case .iq2XS: (Layout.superBlock, Layout.iq2XSBytes)
    case .iq2S: (Layout.superBlock, Layout.iq2SBytes)
    case .iq3XXS: (Layout.superBlock, Layout.iq3XXSBytes)
    case .iq3S: (Layout.superBlock, Layout.iq3SBytes)
    case .iq4NL: (Layout.affineGroup, Layout.iq4NLBytes)
    case .iq4XS: (Layout.superBlock, Layout.iq4XSBytes)
    case .tq1Zero: (Layout.superBlock, Layout.tq1ZeroBytes)
    case .tq2Zero: (Layout.superBlock, Layout.tq2ZeroBytes)
    case .mxfp4: (Layout.affineGroup, Layout.mxfp4Bytes)
    case .nvfp4: (Layout.doubleGroup, Layout.nvfp4Bytes)
    case .q1Zero: (Layout.halfBlock, Layout.q1ZeroBytes)
    case .q2Zero: (Layout.doubleGroup, Layout.q2ZeroBytes)
    case .pq2Zero: (Layout.halfBlock, Layout.pq2ZeroBytes)
    }
  }

  public var affineBits: Int? {
    let binaryPair = 2
    let nibble = 4
    switch self {
    case .q1Zero, .q2Zero, .pq2Zero, .tq1Zero, .tq2Zero: return binaryPair
    case .q4Zero, .q4One, .q4K: return nibble
    case .q5Zero, .q5One, .q5K, .q8Zero, .q8One: return UInt8.bitWidth
    default: return nil
    }
  }

  // Each 32-value MLX affine group includes a half-precision scale and bias.
  public func weightBytes(elements: Int64) throws -> Int64 {
    let bytes: Int64
    let group: Int64
    if let affineBits {
      group = Int64(Layout.affineGroup)
      bytes = Int64(MemoryLayout<UInt32>.size * (affineBits + 1))
    } else {
      group = 1
      switch self {
      case .f16, .bf16, .q2K, .q3K, .q6K, .iq4NL, .iq4XS, .nvfp4, .e4m3,
        .iq1S, .iq1M, .iq2XXS, .iq2XS, .iq2S, .iq3XXS, .iq3S:
        bytes = Int64(MemoryLayout<Float16>.size)
      default:
        bytes = Int64(MemoryLayout<Float>.size)
      }
    }
    guard elements > 0, elements.isMultiple(of: Int64(block.elements)),
      elements / group <= Int64.max / bytes
    else { throw GGUFError("Invalid decoded size for \(self).") }
    return elements / group * bytes
  }

  public func byteCount(_ shape: [Int]) throws -> Int {
    let matrixRank = 2
    let expertRank = 3
    guard let width = shape.last, width.isMultiple(of: block.elements),
      block.elements == 1 || shape.count == matrixRank || shape.count == expertRank
    else { throw GGUFError("Invalid shape \(shape) for \(self).") }
    var elements = 1
    for dimension in shape {
      guard dimension > 0, elements <= Int.max / dimension else {
        throw GGUFError("Invalid tensor dimensions for \(self).")
      }
      elements *= dimension
    }
    let blocks = elements / block.elements
    guard blocks <= Int.max / block.bytes else { throw GGUFError("Tensor size overflow.") }
    return blocks * block.bytes
  }

  static let cancellationBlocks = 256

  public struct Affine: Sendable {
    public let bits: Int
    public internal(set) var bytes: [UInt8]
    public internal(set) var scales: [Float16]
    public internal(set) var biases: [Float16]
  }

  public enum Decoded: Sendable {
    case affine(Affine)
    case float([Float])
    case half([Float16])
  }

  /// Decode blocks that cannot be loaded directly as native floating-point tensors.
  public func decode(_ data: Data, checkCancellation: () throws -> Void) throws -> Decoded {
    switch self {
    case .mxfp4:
      return .float(try decodeFourBit(data, checkCancellation: checkCancellation))
    case .iq1S, .iq1M, .iq2XXS, .iq2XS, .iq2S, .iq3XXS, .iq3S:
      return .half(try decodeIQ(data, checkCancellation: checkCancellation))
    case .iq4NL, .iq4XS, .nvfp4:
      return .half(try decodeFourBit(data, checkCancellation: checkCancellation))
    case .e4m3:
      return .half(
        try Self.decodeScalars(count: data.count, checkCancellation: checkCancellation) { index in
          Float16(Self.float8(data[data.startIndex + index]))
        })
    case .i8, .i16, .i32, .i64, .f64, .q8K:
      return .float(try decodeFloat32(data, checkCancellation: checkCancellation))
    case .q2K, .q3K:
      return .half(try decodeSmallK(data, checkCancellation: checkCancellation))
    case .q6K:
      return .half(try Self.decodeQ6K(data, checkCancellation: checkCancellation))
    default:
      return .affine(try repack(data, checkCancellation: checkCancellation))
    }
  }
}
