//
//  GGUFHadamard.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import LMDGGUF
import LMDWeights
import MLX
import MLXLMCommon
import MLXNN

extension GGUFHadamard {
  func substitute(
    in model: Module,
    bits: [String: Int],
    weights: inout [String: MLXArray],
    vectors: [Int: MLXArray]
  ) throws {
    var modules: [Int: [HadamardQuantizedModule]] = [:]
    for (path, depth) in bits {
      guard let scales = weights["\(path).scales"],
        let vector = vectors[scales.dim(1) * GGUFModelWeights.groupSize]
      else { throw GGUFError("Missing Prism signs for \(path).") }
      weights["\(path).signs"] = vector
      modules[depth, default: []].append(
        .init(path: path, block: Self.block, embedding: path.hasSuffix(".embed_tokens"))
      )
    }
    for (depth, entries) in modules {
      let manifest = HadamardQuantizedManifest(
        baseModelType: "qwen3_5",
        tensorNamespace: "mlx-vlm-qwen3_5",
        gdnActivationLayout: "grouped",
        modules: entries,
        quantization: .init(groupSize: GGUFModelWeights.groupSize, bits: depth)
      )
      try HadamardQuantizedCheckpointPolicy(
        manifest: manifest,
        baseModelType: "qwen3_5",
        tensorNamespace: "mlx-vlm-qwen3_5"
      ).substituteModules(in: model)
    }
  }
}
