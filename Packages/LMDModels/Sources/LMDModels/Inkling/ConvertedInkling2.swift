//
//  ConvertedInkling2.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXScriptedLM
import MLXVLM

/// The library's Inkling 2 model, with support for checkpoints that mlx-vlm and oMLX converted.
final class ConvertedInkling2: ForwardingLanguageModel, VLMModel, KVCacheDimensionProvider,
  InputOnlyEmbeddingsProviding, ModelComponentsProviding, PreparedInputSplitting
{
  private let model: Inkling2

  var kvHeads: [Int] { model.kvHeads }
  var kvCacheStart: KVCacheStart { model.kvCacheStart }
  var inputOnlyEmbeddings: [Embedding] { model.inputOnlyEmbeddings }
  var modelComponents: [ModelComponent: [CheckpointComponent]] { model.modelComponents }
  var onDemandComponents: [AnyOnDemandComponent] { model.onDemandComponents }

  init(_ configuration: Inkling2Configuration) {
    model = Inkling2(configuration)
    super.init(wrapping: model)
  }

  override func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    if checkpoint.weights.keys.contains(where: Self.isOriginal) {
      // The library removes the model prefix from the weights but not from the settings.
      return try super.prepareCheckpoint(checkpoint).mapNames(Self.names.mapName)
    }
    return try super.prepareCheckpoint(convert(checkpoint))
  }

  func splitPreparedInput(_ input: LMInput, droppingFirst prefixTokenCount: Int) -> LMInput? {
    model.splitPreparedInput(input, droppingFirst: prefixTokenCount)
  }

  private static func isOriginal(_ name: String) -> Bool {
    name.hasPrefix("model.llm.") || name.hasPrefix("model.visual.")
  }

  private func convert(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let separate = checkpoint.weights["language_model.model.embed_tokens.weight"] != nil
    let fused = checkpoint.weights["model.embed.weight"] != nil
    let modules = checkpoint.perLayerQuantization?.perLayerQuantization
    let mapped = try checkpoint.mapNames { name in
      // Quantization settings refer to modules, and some rules match only a tensor name.
      let suffix = modules?[name] == nil ? "" : ".weight"
      return Self.names.mapName(name + suffix).map { String($0.dropLast(suffix.count)) }
    }
    guard separate || fused else { return mapped }

    let text = model.config.textConfiguration
    var layout = Inkling2Layout(weights: mapped.weights, settings: mapped.perLayerQuantization)
    if fused { try layout.unpack(text) }
    if separate { try layout.joinExperts(text, float32Suffixes: Self.float32Suffixes) }
    let metadata = Dictionary(
      uniqueKeysWithValues: layout.weights.keys.map { name in
        (name, mapped.metadata(forWeight: layout.origins[name] ?? name))
      })
    return ModelCheckpoint(
      weights: layout.weights,
      metadata: mapped.metadata,
      weightMetadata: metadata,
      perLayerQuantization: layout.settings)
  }

  private static let float32Suffixes = [
    ".mlp.gate.weight", ".forget_gate_proj.weight", ".message_gate_proj.weight",
  ]

  /// The rules convert mlx-vlm and oMLX names. They only remove the model prefix from other names.
  private static let names = CheckpointNameMapping([
    .replacePrefix("model.embed", with: "language_model.embed_tokens"),
    .replacePrefix("model.embed_norm", with: "language_model.embed_norm"),
    .replacePrefix("model.final_input", with: "language_model.final_input"),
    .replacePrefix("model.norm", with: "language_model.norm"),
    .replacePrefix("model.layers", with: "language_model.layers"),
    .replacePrefix("model", with: ""),
    .replacePrefix("language_model.lm_head", with: "lm_head"),
    .replacePrefix("language_model.model", with: "language_model"),
    .replacePrefix("language_model.message_queries", with: "language_model.message_input.query"),
    .replacePrefix("vision_tower.backbone", with: "vision_tower"),
    .replacePrefix("vision_tower.ln_pre", with: "vision_tower.pre_layernorm"),
    .replacePrefix("vision_tower.proj_in", with: "vision_tower.merger.linear_1"),
    .replacePrefix("vision_tower.proj_out", with: "vision_tower.merger.linear_2"),
    .replaceMatches(
      #"embeddings\.position_embedding$"#, with: "embeddings.position_embedding.weight"),
    .replaceMatches(#"(vision_tower\.layers\.\d+)\.ln_1\."#, with: "$1.layernorm_before."),
    .replaceMatches(#"(vision_tower\.layers\.\d+)\.ln_2\."#, with: "$1.layernorm_after."),
    .replaceMatches(#"(vision_tower\.layers\.\d+)\.mlp\.c_fc\."#, with: "$1.mlp.fc1."),
    .replaceMatches(#"(vision_tower\.layers\.\d+)\.mlp\.c_proj\."#, with: "$1.mlp.fc2."),
    .replaceMatches(#"(vision_tower\.layers\.\d+)\.ls_(\d)\.gamma$"#, with: "$1.lambda_$2"),
    .replaceMatches(#"\.attn_input\."#, with: ".attention_input."),
    .replaceMatches(#"\.attn_conv$"#, with: ".post_attention_convolution.conv1d.weight"),
    .replaceMatches(#"\.mlp_conv$"#, with: ".post_mlp_convolution.conv1d.weight"),
    .replaceMatches(#"\.attn_sconv\.conv\."#, with: ".post_attention_convolution.conv1d."),
    .replaceMatches(#"\.mlp_sconv\.conv\."#, with: ".post_mlp_convolution.conv1d."),
    .replaceMatches(#"\.attn_norm\."#, with: ".input_layernorm."),
    .replaceMatches(#"\.(q|k|v)_input_norm\."#, with: ".$1_input_layernorm."),
    .replaceMatches(#"\.mlp_norm\."#, with: ".post_attention_layernorm."),
    .replaceMatches(#"\.controllers\.attn\."#, with: ".q_message_gate."),
    .replaceMatches(#"\.controllers\.(k|v|mlp)\."#, with: ".$1_message_gate."),
    .replaceMatches(#"\.attn\."#, with: ".self_attn."),
    .replaceMatches(#"\.self_attn\.(k|v)_conv$"#, with: ".self_attn.$1_sconv.conv1d.weight"),
    .replaceMatches(#"\.self_attn\.(k|v)_static$"#, with: ".self_attn.$1_sconv.static_weight"),
    .replaceMatches(#"_sconv\.conv\.weight$"#, with: "_sconv.conv1d.weight"),
    .replaceMatches(#"\.q_scale$"#, with: ".q_l2_clip.scale"),
    .replaceMatches(#"\.(r|rel)_scale$"#, with: ".rel_l2_clip.scale"),
    .replaceMatches(#"\.rel_proj$"#, with: ".rel_logits_proj.proj"),
    .replaceMatches(#"_message_gate\.down_weight$"#, with: "_message_gate.down_proj.weight"),
    .replaceMatches(
      #"_message_gate\.forget_weight$"#, with: "_message_gate.forget_gate_proj.weight"),
    .replaceMatches(
      #"_message_gate\.gain_weight$"#, with: "_message_gate.message_gate_proj.weight"),
    .replaceMatches(#"\.mlp\.(router_weight|gate_weight)$"#, with: ".mlp.gate.weight"),
    .replaceMatches(
      #"\.mlp\.(router_bias|e_score_correction_bias)$"#, with: ".mlp.gate.e_score_correction_bias"),
    .replaceMatches(#"\.mlp\.switch_mlp\."#, with: ".mlp.experts."),
    .replaceMatches(#"\.experts\.w13\."#, with: ".experts.gate_up_proj."),
    .replaceMatches(#"\.experts\.w2\."#, with: ".experts.down_proj."),
  ])
}
