//
//  ColQwen25Model.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "ColQwen25Model")

final class ColQwen25Model: Module, BaseLanguageModel {
  @ModuleInfo var vlm: Qwen25VL
  @ModuleInfo(key: "embedding_proj_layer") var projector: Linear

  init(_ config: ColQwen25Geometry) {
    _vlm.wrappedValue = Qwen25VL(config.backbone)
    _projector.wrappedValue = Linear(
      config.backbone.textConfiguration.hiddenSize, config.embeddingWidth)
  }

  func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    var backbone: [String: MLXArray] = [:]
    var result: [String: MLXArray] = [:]
    for (key, tensor) in weights {
      if key.hasPrefix("embedding_proj_layer.") {
        result[key] = tensor
        continue
      }
      guard key.hasPrefix("vlm.") else {
        throw ColQwen25Error.checkpoint("Unexpected ColQwen2.5 weight: \(key).")
      }
      let suffix = String(key.dropFirst("vlm.".count))
      let name: String
      if suffix.hasPrefix("model.visual.") {
        name = "vision_tower." + suffix.dropFirst("model.visual.".count)
      } else if suffix.hasPrefix("model.language_model.") {
        name = "language_model.model." + suffix.dropFirst("model.language_model.".count)
      } else if suffix.hasPrefix("language_model.") || suffix.hasPrefix("vision_tower.") {
        name = suffix
      } else if suffix == "lm_head.weight" {
        continue
      } else {
        throw ColQwen25Error.checkpoint("Unexpected ColQwen2.5 backbone weight: \(key).")
      }
      guard backbone.updateValue(tensor, forKey: name) == nil else {
        throw ColQwen25Error.checkpoint("Duplicate ColQwen2.5 backbone weight: \(name).")
      }
    }
    for (name, tensor) in vlm.sanitize(weights: backbone) {
      result["vlm." + name] = tensor
    }
    return result
  }

  struct Image {
    let pixels: MLXArray
    let frame: THW
  }

  func rows(tokens: [Int], image: Image?) throws -> ColQwen25Embedding {
    let ids = MLXArray(tokens).expandedDimensions(axis: 0)
    let embeddings = try image.map { image in
      try vlm.mergedVisionEmbeds(
        inputIds: ids,
        pixelValues: image.pixels.asType(vlm.visionInputDType),
        frames: [image.frame]
      ) { state in
        try Task.checkCancellation()
        try MLX.checkedEval(state)
      }
    }
    // ColQwen2.5 projects each decoder row before the language head scores the vocabulary.
    let hidden = try vlm.decoderHiddenStates(
      ids, embeddings: embeddings, beforeLayer: Task.checkCancellation
    ) { try MLX.checkedEval($0) }
    let normalized = projector(hidden).asType(.float32).l2Normalized()
    try MLX.checkedEval(normalized)
    let vectors = (0..<tokens.count).map { normalized[0, $0].asArray(Float.self) }
    guard
      vectors.allSatisfy({ row in
        row.allSatisfy(\.isFinite) && row.contains(where: { $0 != 0 })
      })
    else { throw ColQwen25Error.invalidOutput }
    log.debug("colqwen25.projected rows=\(vectors.count, privacy: .public)")
    return ColQwen25Embedding(vectors: vectors)
  }
}
