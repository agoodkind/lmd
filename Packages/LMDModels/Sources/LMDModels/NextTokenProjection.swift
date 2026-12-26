//
//  NextTokenProjection.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXNN

/// Keep only the final matrix tiles when a quantized head scores the next token.
///
/// MLX changes the reduction order when a product uses a vector kernel or a different number of
/// split-K partitions. The retained rows preserve both choices and return the same scores.
enum NextTokenProjection {
  private static let kernelTile = 32
  private static let rowTile = 64
  private static let partitionTiles = 512
  private static let evenBits = 2
  private static let narrowBits = 4...8

  static func rows(_ hidden: MLXArray, projection: Module) -> MLXArray {
    let outputs: Int
    switch projection {
    case let head as QuantizedLinear where type(of: head) == QuantizedLinear.self:
      outputs = head.weight.dim(0)
    case let table as QuantizedEmbedding where type(of: table) == QuantizedEmbedding.self:
      outputs = table.weight.dim(0)
    default: return hidden
    }
    guard hidden.dim(0) == 1, let settings = projection as? any Quantized,
      settings.mode == .affine, narrowBits.contains(settings.bits),
      settings.bits.isMultiple(of: evenBits)
    else { return hidden }
    let count = hidden.dim(1)
    let width = hidden.dim(-1)
    let alignment = max(kernelTile, settings.groupSize)
    func partitions(_ rows: Int) -> Int {
      let tiles = tiles(rows) * tiles(outputs)
      let limit = min(max(1, partitionTiles / tiles), width / alignment)
      return stride(from: limit, to: 1, by: -1).first { width.isMultiple(of: $0 * alignment) } ?? 1
    }
    let complete = partitions(count)
    var start = max(0, (count - kernelTile - 1) / rowTile * rowTile)
    while start > 0, partitions(count - start) != complete { start -= rowTile }
    return start > 0 ? hidden[0..., start..., 0...] : hidden
  }

  private static func tiles(_ size: Int) -> Int { (size + kernelTile - 1) / kernelTile }
}
