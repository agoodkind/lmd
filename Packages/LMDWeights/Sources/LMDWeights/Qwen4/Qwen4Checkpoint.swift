//
//  Qwen4Checkpoint.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX

private enum Qwen4CheckpointError: Error {
  case incompleteShards(String)
  case inconsistentHash(String)
  case missingProjection(String)
}

// MARK: - Qwen4Checkpoint

public enum Qwen4Checkpoint {
  public static func sanitize(
    weights: [String: MLXArray],
    excluding excludedCheckpointNamespaces: [String],
    tables: [Qwen4NGram?]
  ) throws -> [String: MLXArray] {
    // The original checkpoint stores offsets from one. MLX stores the final norm scales.
    let projections = 2
    let outputAxis = -2
    let kernelRank = 3
    let foldNorms = weights.keys.contains { name in
      name.hasPrefix("model.language_model.")
        || (name.hasPrefix("language_model.") && name.contains(".ngram_embedding.shards."))
    }
    let norms = [
      "hc_norm", "q_norm", "k_norm", "q_layernorm", "k_layernorm",
      "norm_key", "norm_query", "norm_conv",
    ]
    var result = [String: MLXArray]()
    for (original, tensor) in weights {
      if excludedCheckpointNamespaces.contains(where: { original.hasPrefix($0 + ".") }) {
        continue
      }
      var key = original
      if key.hasPrefix("model.language_model.") {
        key = "model." + key.dropFirst("model.language_model.".count)
      } else if key.hasPrefix("language_model.") {
        key.removeFirst("language_model.".count)
      }
      if key.hasSuffix("rotary_emb.inv_freq") { continue }
      if key.hasSuffix(".mlp.experts.gate_up_proj") {
        let parts = tensor.split(parts: projections, axis: outputAxis)
        let base = key.dropLast("experts.gate_up_proj".count)
        result[base + "switch_mlp.gate_proj.weight"] = parts[0]
        result[base + "switch_mlp.up_proj.weight"] = parts[1]
        continue
      }
      key = key.replacingOccurrences(
        of: ".mlp.experts.down_proj", with: ".mlp.switch_mlp.down_proj.weight")
      key = key.replacingOccurrences(
        of: ".ngram_embedding.shard_", with: ".ngram_embedding.shards.")
      if key.hasSuffix("conv1d.weight"), tensor.ndim == kernelRank, tensor.dim(1) == 1 {
        result[key] = tensor.swappedAxes(1, -1)
      } else if foldNorms, norms.contains(where: { key.hasSuffix(".\($0).weight") }) {
        result[key] = tensor + 1
      } else {
        result[key] = tensor
      }
    }
    try mergeInjectionWeights(&result, outputAxis: outputAxis)
    for (index, table) in tables.enumerated() {
      guard let table else { continue }
      try table.convert(&result, prefix: "model.layers.\(index).ple.ple_embedding.")
    }
    return result
  }

  private static func mergeInjectionWeights(_ result: inout [String: MLXArray], outputAxis: Int)
    throws
  {
    for key in result.keys.filter({ $0.contains(".block_inject_weight.") }) {
      let target = key.replacingOccurrences(
        of: ".block_inject_weight.", with: ".input_mix_weight_down.")
      guard let down = result[target], let inject = result.removeValue(forKey: key) else {
        throw Qwen4CheckpointError.missingProjection(target)
      }
      result[target] = concatenated([down, inject], axis: outputAxis)
    }
  }
}

// MARK: - Qwen4NGram

extension Qwen4NGram {
  func convert(_ weights: inout [String: MLXArray], prefix: String) throws {
    var offset: Int64 = 0
    let offsets = sizes.map { size in
      defer { offset += Int64(size) }
      return offset
    }
    for (suffix, expected) in [
      ("layer_multipliers", multipliers),
      ("ngram_heads_vocab_sizes", sizes.map(Int64.init)),
      ("ngram_heads_offsets", offsets),
    ] {
      if let saved = weights.removeValue(forKey: prefix + suffix),
        saved.asArray(Int64.self) != expected
      {
        throw Qwen4CheckpointError.inconsistentHash(prefix + suffix)
      }
    }

    // HF shards divide the padded table evenly. MLX divides it at head boundaries.
    let table = prefix + "ngram_embedding."
    let shards = table + "shards."
    for suffix in ["weight", "scales", "biases"] {
      guard let rows = weights[shards + "0." + suffix]?.dim(0) else { continue }
      guard rows > 0 else { throw Qwen4CheckpointError.incompleteShards(shards) }
      var start = 0
      for (head, size) in sizes.enumerated() {
        let end = start + size
        var pieces = [MLXArray]()
        while start < end {
          let index = start / rows
          let key = "\(shards)\(index).\(suffix)"
          guard let shard = weights[key], shard.dim(0) == rows else {
            throw Qwen4CheckpointError.incompleteShards(key)
          }
          let from = start % rows
          let count = min(rows - from, end - start)
          pieces.append(shard[from..<(from + count)])
          start += count
        }
        weights["\(table)\(head).\(suffix)"] = concatenated(pieces, axis: 0)
      }
    }
    for key in weights.keys.filter({ $0.hasPrefix(shards) }) {
      weights.removeValue(forKey: key)
    }
  }
}
