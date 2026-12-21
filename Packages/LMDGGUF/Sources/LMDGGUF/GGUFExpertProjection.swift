//
//  GGUFExpertProjection.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFExpertProjection: Sendable {
  public let span: GGUFExpertSpan
  public let shape: [Int]
  public let storage: GGUFStorage
  public let bytes: Int
  public let experts: Int
  private let stride: Int
  private let first: Int

  init(_ tensor: GGUFArchive.Tensor, shape: [Int], fused: Bool = false, up: Bool = false) throws {
    let matrixRank = 2
    guard let source = tensor.expertSpan, let quantity = tensor.shape.first, quantity > 0,
      shape.count == matrixRank, !up || fused, source.start >= 0, source.count >= 1,
      source.start <= Int.max - source.count
    else { throw GGUFError("Invalid GGUF expert source.") }
    let paired = 2
    let parts = fused ? paired : 1
    let rows = try Self.multiply(shape[0], parts)
    let size = try tensor.storage.byteCount(shape)
    let step = try Self.multiply(size, parts)
    guard tensor.shape == [quantity, rows, shape[1]],
      try Self.multiply(step, quantity) == source.count
    else { throw GGUFError("Invalid expert stack \(source.name).") }
    self.span = source
    self.shape = shape
    self.storage = tensor.storage
    self.bytes = size
    self.experts = quantity
    self.stride = step
    self.first = source.start + (up ? size : 0)
  }

  public func offset(_ expert: Int) throws -> Int64 {
    guard (0..<experts).contains(expert) else {
      throw GGUFError("Invalid expert index for \(span.name).")
    }
    // The complete stack fits in the file, including both halves of a fused projection.
    return Int64(first + expert * stride)
  }

  private static func multiply(_ lhs: Int, _ rhs: Int) throws -> Int {
    let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    guard !overflow, value > 0 else { throw GGUFError("Expert size overflow.") }
    return value
  }
}

// MARK: - GGUFExpertLayer

public struct GGUFExpertLayer: Sendable {
  public let gate: GGUFExpertProjection
  public let up: GGUFExpertProjection
  public let down: GGUFExpertProjection

  public func validateSources() throws {
    let gateFile = gate.span.shard
    let upFile = up.span.shard
    let downFile = down.span.shard
    try gateFile.validate()
    if upFile !== gateFile { try upFile.validate() }
    if downFile !== gateFile, downFile !== upFile { try downFile.validate() }
  }

  init(
    gate: GGUFArchive.Tensor,
    up: GGUFArchive.Tensor,
    down: GGUFArchive.Tensor,
    fused: Bool,
    hidden: Int,
    width: Int
  ) throws {
    self.gate = try GGUFExpertProjection(gate, shape: [width, hidden], fused: fused)
    self.up = try GGUFExpertProjection(up, shape: [width, hidden], fused: fused, up: fused)
    self.down = try GGUFExpertProjection(down, shape: [hidden, width])
  }
}
