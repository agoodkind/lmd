//
//  GGUFLoRA.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX

struct LoRAProjection: Sendable {
  let layer: Int
  let name: String
  let leftKey: String
  let rightKey: String
  let input: Int
  let output: Int
  let rank: Int
  let scale: Float

}

// MARK: - GGUFLoRA

struct GGUFLoRA {
  let pairs: [LoRAProjection]
  let bufferSizes: [Int64]

  init(data: Data, source: URL) throws {
    let archive = try GGUFArchive(singleFile: data, source: source)
    pairs = try Self.inspect(archive)
    bufferSizes = archive.tensors.values.map { Int64($0.data.count) }
  }

  static func weights(_ data: Data, source: URL) throws -> [String: MLXArray] {
    let archive = try GGUFArchive(singleFile: data, source: source)
    return try archive.tensors.mapValues { tensor in
      try Task.checkCancellation()
      let type: DType = tensor.storage == .f16 ? .float16 : .float32
      return MLXArray(tensor.data, tensor.shape, dtype: type)
    }
  }

  private static let projections = [
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
  ]

  private static func inspect(_ archive: GGUFArchive) throws -> [LoRAProjection] {
    let metadata = archive.metadata
    guard case .text("adapter") = metadata["general.type"],
      case .text("lora") = metadata["adapter.type"],
      case .text("qwen2") = metadata["general.architecture"],
      !metadata.keys.contains(where: { $0.hasPrefix("adapter.alora.") }),
      case .float(let alpha) = metadata["adapter.lora.alpha"], alpha.isFinite
    else { throw GGUFError("Use a plain Qwen2 LoRA adapter with finite alpha.") }
    let rankCount = 2
    guard !archive.tensors.isEmpty,
      archive.tensors.values.allSatisfy({ tensor in
        tensor.shape.count == rankCount && [.f32, .f16].contains(tensor.storage)
      })
    else {
      throw GGUFError("Use two-dimensional F32 or F16 GGUF LoRA tensors.")
    }
    var result = [LoRAProjection]()
    let fieldCount = 5
    let weightIndex = 3
    let nameIndex = 2
    let pairSize = 2
    for leftKey in archive.tensors.keys.sorted() where leftKey.hasSuffix(".lora_a") {
      let fields = leftKey.split(separator: ".", omittingEmptySubsequences: false)
      guard fields.count == fieldCount, fields[0] == "blk", fields[weightIndex] == "weight",
        let layer = Int(fields[1]), layer >= 0, fields[1] == String(layer),
        let name = projections[String(fields[nameIndex])],
        let left = archive.tensors[leftKey]
      else { throw GGUFError("Unsupported LoRA tensor \(leftKey).") }
      let rightKey = String(leftKey.dropLast()) + "b"
      let rank = left.shape[0]
      guard let right = archive.tensors[rightKey], right.shape[1] == rank else {
        throw GGUFError("Check the GGUF LoRA A/B rank for \(leftKey).")
      }
      // llama.cpp treats a zero alpha as unit scale.
      let scale = alpha == 0 ? 1 : alpha / Float(rank)
      result.append(
        .init(
          layer: layer,
          name: name,
          leftKey: leftKey,
          rightKey: rightKey,
          input: left.shape[1],
          output: right.shape[0],
          rank: rank,
          scale: scale))
    }
    guard result.count * pairSize == archive.tensors.count else {
      throw GGUFError("Supply only complete decoder LoRA A/B pairs.")
    }
    return result
  }
}
