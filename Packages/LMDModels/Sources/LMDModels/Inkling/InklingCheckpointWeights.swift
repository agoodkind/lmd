//
//  InklingCheckpointWeights.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

private let matrixRank = 2
private let kernelRank = 3

enum InklingCheckpointWeights {
  static func prepare(
    _ checkpoint: ModelCheckpoint,
    text: InklingTextModel,
    configuration: InklingTextConfiguration,
    modelOpt: Bool
  ) throws -> ModelCheckpoint {
    guard checkpoint.perLayerQuantization == nil else {
      throw ModelFactoryError.invalidConfiguration(
        "Use floating-point or raw ModelOpt NVFP4 Inkling checkpoint weights.")
    }
    var result = checkpoint
    result.weights = try remap(
      checkpoint.weights, text: text, configuration: configuration, modelOpt: modelOpt)
    return result
  }

  private static func remap(
    _ original: [String: MLXArray],
    text: InklingTextModel,
    configuration: InklingTextConfiguration,
    modelOpt: Bool
  ) throws -> [String: MLXArray] {
    let raw = original.filter { entry in
      !entry.key.hasPrefix("model.mtp.") && !entry.key.hasSuffix("training_args")
    }
    guard modelOpt || !raw.keys.contains(where: { $0.hasSuffix(".scale2") })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Raw Inkling NVFP4 expert scales require ModelOpt NVFP4 checkpoint metadata."
      )
    }
    var mapper = Mapper(raw: raw, configuration: configuration, modelOpt: modelOpt)
    return try mapper.remap(text)
  }

  private struct Mapper {
    var raw: [String: MLXArray]
    let configuration: InklingTextConfiguration
    let modelOpt: Bool
    var result: [String: MLXArray] = [:]

    mutating func store(_ key: String, _ value: MLXArray) throws {
      if modelOpt, ![.float16, .bfloat16, .float32].contains(value.dtype),
        !key.contains(".mlp.switch_mlp.")
      {
        throw ModelFactoryError.invalidConfiguration(
          "Expected a floating-point ModelOpt NVFP4 Inkling tensor at \(key).")
      }
      guard result.updateValue(value, forKey: key) == nil else {
        throw ModelFactoryError.invalidConfiguration(
          "Duplicate Inkling checkpoint tensor \(key).")
      }
    }

    mutating func move(
      _ old: String, _ new: String, transform: (MLXArray) throws -> MLXArray = \.self
    )
      throws
    {
      if let value = raw.removeValue(forKey: old) { try store(new, transform(value)) }
    }

    mutating func take(_ name: String) throws -> MLXArray {
      guard let value = raw.removeValue(forKey: name),
        [.float16, .bfloat16, .float32].contains(value.dtype)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Missing floating-point Inkling tensor \(name).")
      }
      return value
    }

    mutating func remapLayer(_ index: Int) throws {
      let source = "model.llm.layers.\(index)."
      let target = "language_model.model.layers.\(index)."
      let qkvr = ["wq_du", "wk_dv", "wv_dv", "wr_du"].map { name in
        source + "attn." + name + ".weight"
      }
      if qkvr.contains(where: { raw[$0] != nil }) {
        let parts = try qkvr.map { try take($0) }
        guard let first = parts.first,
          parts.allSatisfy({ part in
            part.ndim == matrixRank && part.dim(1) == configuration.hiddenSize
              && part.dtype == first.dtype
          })
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Check Inkling layer \(index) attention projection shapes.")
        }
        try store(target + "self_attn.qkvr_proj.weight", concatenated(parts, axis: 0))
      }
      for (from, to) in [
        ("attn.wo_ud.weight", "self_attn.o_proj.weight"),
        ("attn.q_norm.weight", "self_attn.q_norm.weight"),
        ("attn.k_norm.weight", "self_attn.k_norm.weight"),
        ("attn.rel_logits_proj.weight", "self_attn.rel_proj"),
        ("attn.rel_logits_proj.proj", "self_attn.rel_proj"),
        ("attn_norm.weight", "input_layernorm.weight"),
        ("mlp_norm.weight", "post_attention_layernorm.weight"),
      ] {
        try move(source + from, target + to)
      }
      for (from, to) in [
        ("attn.k_sconv.weight", "self_attn.k_sconv.conv.weight"),
        ("attn.v_sconv.weight", "self_attn.v_sconv.conv.weight"),
        ("attn_sconv.weight", "attn_sconv.conv.weight"),
        ("mlp_sconv.weight", "mlp_sconv.conv.weight"),
      ] {
        try move(source + from, target + to, transform: convolution)
      }
      guard configuration.mlpLayerTypes[index] == "dense" else { return }
      if let fused = raw.removeValue(forKey: source + "mlp.w13_dn.weight") {
        let gateChannels = 2
        let width = configuration.mlpWidth
        guard fused.shape == [gateChannels * width, configuration.hiddenSize] else {
          throw ModelFactoryError.invalidConfiguration(
            "Check Inkling layer \(index) dense gate and up dimensions.")
        }
        let split = fused.reshaped(width, gateChannels, configuration.hiddenSize)
        try store(target + "mlp.gate_proj.weight", contiguous(split[0..., 0, 0...]))
        try store(target + "mlp.up_proj.weight", contiguous(split[0..., 1, 0...]))
      }
      try move(source + "mlp.w2_md.weight", target + "mlp.down_proj.weight")
      try move(source + "mlp.global_scale", target + "mlp.global_scale")
    }

    mutating func remap(_ text: InklingTextModel) throws -> [String: MLXArray] {
      try move("model.llm.embed.weight", "language_model.model.embed_tokens.weight")
      try move("model.llm.unembed.weight", "language_model.lm_head.weight")
      try move("model.llm.embed_norm.weight", "language_model.model.embed_norm.weight")
      try move("model.llm.norm.weight", "language_model.model.norm.weight")
      for index in 0..<configuration.layers { try remapLayer(index) }
      let experts = try text.prepareExpertCheckpoint(
        ModelCheckpoint(weights: raw), modelOpt: modelOpt)
      for (key, value) in experts.weights {
        let destination: String
        if key.hasPrefix("model.layers.") {
          destination = "language_model." + key
        } else if let part = removingPrefix("model.visual.layers.linear_", from: key) {
          destination = visionLayer(part, module: "projection")
        } else if let part = removingPrefix("model.visual.layers.norm_", from: key) {
          destination = visionLayer(part, module: "layer_norm")
        } else if let part = removingPrefix("model.visual.", from: key) {
          destination = "vision_tower." + part
        } else if let part = removingPrefix("model.audio.encoder.", from: key) {
          destination = "audio_tower.embed_audio_tokens." + part
        } else if key == "model.audio.final_norm.weight" {
          destination = "audio_tower.norm.weight"
        } else {
          destination = key
        }
        try store(destination, value)
      }
      return result
    }

  }

  private static func convolution(_ weight: MLXArray) throws -> MLXArray {
    if weight.ndim == matrixRank { return weight.expandedDimensions(axis: -1) }
    if weight.ndim == kernelRank, weight.dim(-1) == 1 { return weight }
    if weight.ndim == kernelRank, weight.dim(1) == 1 {
      return contiguous(weight.swappedAxes(1, -1))
    }
    throw ModelFactoryError.invalidConfiguration(
      "Check the Inkling depthwise convolution tensor shape.")
  }

  private static func visionLayer(_ part: String, module: String) -> String {
    let pieces = part.split(separator: ".", maxSplits: 1)
    let pathComponents = 2
    guard pieces.count == pathComponents else { return "vision_tower." + part }
    return "vision_tower.encoder_layers.\(pieces[0]).\(module).\(pieces[1])"
  }
}

private func removingPrefix(_ prefix: String, from key: String) -> String? {
  key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : nil
}
