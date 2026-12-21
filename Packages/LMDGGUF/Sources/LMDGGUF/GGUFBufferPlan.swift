//
//  GGUFBufferPlan.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

/// The decoder needs only the tensor layout to compute resident memory.
public protocol GGUFWeight {
  var shape: [Int] { get }
  var storage: GGUFStorage { get }
  var ngramHead: Bool { get }
  var rowCapacity: Int { get }
  var rowBytes: Int { get }
}

// MARK: - GGUFBufferPlan

public struct GGUFBufferPlan: Sendable {
  public let bytes: Int64
  public let bits: Int
  public let buffers: [Int64]
  public let rows: [GGUFRowWorkspace]

  public init(_ tensors: some Sequence<some GGUFWeight>) throws {
    var total: Int64 = 0
    var fullBytes: Int64 = 0
    var elements: Int64 = 0
    var allocations = [Int64]()
    var lookups = [GGUFRowWorkspace]()
    for tensor in tensors {
      let count = try tensor.shape.reduce(Int64(1)) { size, dimension in
        guard dimension > 0, size <= Int64.max / Int64(dimension) else {
          throw GGUFError("Invalid tensor dimensions.")
        }
        return size * Int64(dimension)
      }
      let size = try tensor.storage.weightBytes(elements: count)
      guard size <= Int64.max - fullBytes, count <= Int64.max - elements else {
        throw GGUFError("Decoded model size overflow.")
      }
      elements += count
      fullBytes += size
      if tensor.rowCapacity > 0 {
        let row = try GGUFRowWorkspace(tensor)
        let (reserved, overflow) = row.capacity.multipliedReportingOverflow(by: row.rowBytes)
        guard !overflow, reserved <= Int64.max - total else {
          throw GGUFError("Decoded model size overflow.")
        }
        total += reserved
        allocations.append(reserved)
        lookups.append(row)
        continue
      }
      guard size <= Int64.max - total else { throw GGUFError("Decoded model size overflow.") }
      total += size
      if tensor.storage.affineBits != nil {
        let groupSize: Int64 = 32
        let scales = count / groupSize * Int64(MemoryLayout<Float16>.size)
        allocations += [size - scales - scales, scales, scales]
      } else {
        allocations.append(size)
      }
    }
    guard elements > 0 else { throw GGUFError("Missing model weights.") }
    bytes = total
    bits = Int((Double(fullBytes) * Double(UInt8.bitWidth) / Double(elements)).rounded())
    buffers = allocations.sorted(by: >)
    rows = lookups
  }
}

// MARK: - GGUFRowWorkspace

public struct GGUFRowWorkspace: Sendable {
  public enum Decoding: Sendable {
    case direct
    case staged
    case affine(bits: Int64, rotated: Bool)
  }

  public let ngramHead: Bool
  public let capacity: Int64
  public let width: Int64
  public let rowBytes: Int64
  public let encodedRowBytes: Int64
  public let decoding: Decoding

  init(_ tensor: some GGUFWeight) throws {
    let rank = 2
    guard tensor.shape.count == rank, tensor.rowBytes > 0 else {
      throw GGUFError("Invalid embedding dimensions.")
    }
    ngramHead = tensor.ngramHead
    capacity = Int64(tensor.rowCapacity)
    width = Int64(tensor.shape[1])
    rowBytes = Int64(tensor.rowBytes)
    let block = tensor.storage.block
    let blocks = width / Int64(block.elements)
    guard blocks <= Int64.max / Int64(block.bytes) else { throw GGUFError("Tensor size overflow.") }
    encodedRowBytes = blocks * Int64(block.bytes)
    if let bits = tensor.storage.affineBits {
      decoding = .affine(bits: Int64(bits), rotated: tensor.storage == .pq2Zero)
    } else {
      decoding = [.f32, .f16, .bf16].contains(tensor.storage) ? .direct : .staged
    }
  }
}
