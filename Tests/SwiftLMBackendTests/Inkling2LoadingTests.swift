//
//  Inkling2LoadingTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Nimble
import XCTest

/// Each test writes a converted checkpoint, loads it through the model registry and compares
/// the scores with the model that supplied the weights.
final class Inkling2LoadingTests: XCTestCase {
  private typealias Quantization = BaseConfiguration.PerLayerQuantization

  /// Layers 2 and 3 loop twice. Layers 3 and 5 attend to all positions.
  private let configuration = Data(
    """
    {"model_type":"inkling2_loop","text_config":{
      "hidden_size":64,"num_hidden_layers":6,"vocab_size":50,"unpadded_vocab_size":48,
      "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"sliding_window_size":8,
      "local_layer_ids":[0,1,2,4],"d_rel":8,"rel_extent":16,"log_scaling_n_floor":4,
      "log_scaling_alpha":0.1,"qk_l2_clip_threshold":22.6,"rel_l2_clip_threshold":8,
      "n_layers_per_attn_res_block":2,"n_routed_experts":4,"num_experts_per_tok":2,
      "intermediate_size":32,"route_scale":2,
      "loop_config":{"core_start":2,"core_end":4,"num_passes":2,"gate_rank":8}}}
    """.utf8)
  private let layers = 6
  private let globalLayers = [3, 5]
  private let loopLayers = [2, 3]
  private let hidden = 64
  private let nvfp4Scale: Float = 6 * 448

  private func source(_ settings: Quantization) throws -> Inkling2 {
    let model = Inkling2(
      try JSONDecoder().decode(Inkling2Configuration.self, from: configuration))
    let expertGroup = 16
    let bits = 4
    let codesPerWord = 8
    let scale: Float = 0.3
    var parameters = [String: MLXArray]()
    withRandomState(MLXRandom.RandomState(seed: 5)) {
      for (name, value) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
        if name.hasSuffix(".global_scale") {
          parameters[name] = MLXArray.ones(value.shape)
        } else if value.dtype == .uint32 {
          let shape = [value.dim(0), value.dim(1), value.dim(2) * codesPerWord]
          let packed = MLX.quantized(
            MLXRandom.normal(shape) * scale, groupSize: expertGroup, bits: bits, mode: .nvfp4)
          parameters[name] = packed.wq
          parameters[name.replacingOccurrences(of: ".weight", with: ".scales")] = packed.scales
        } else if !name.contains(".experts.") {
          parameters[name] = MLXRandom.normal(value.shape) * scale
        }
      }
    }
    try model.update(parameters: .unflattened(parameters), verify: .noUnusedKeys)
    quantize(model: model) { path, _ in
      guard settings.perLayerQuantization[path] != nil else { return nil }
      return settings.quantization(layer: path)?.asTuple
    }
    // The weight loader also calls prepare, which selects the fused projection kernels.
    try model.prepare()
    return model
  }

  private func scores(_ model: any LanguageModel) -> MLXArray {
    model(MLXArray([1, 2, 3, 4]).reshaped(1, 4), cache: nil)
  }

  private func expectLoad(
    _ weights: [String: MLXArray], _ settings: Quantization?, matches source: Inkling2
  ) async throws {
    let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try save(arrays: weights, url: directory.appending(path: "model.safetensors"))
    await LMDModelTypes.register()
    let model = try await VLMTypeRegistry.shared.createModel(
      configuration: configuration, modelType: "inkling2_loop")
    func load() throws {
      try loadWeights(modelDirectory: directory, model: model, perLayerQuantization: settings)
    }
    try load()
    let tolerance: Float = 1e-4
    let difference = abs(scores(model) - scores(source)).max().item(Float.self)
    expect(difference) < tolerance
  }

  private func settings(_ bits: [String: Int]) -> Quantization {
    let group = 64
    let fallback = 4
    return Quantization(
      quantization: .init(groupSize: group, bits: fallback),
      perLayerQuantization: bits.mapValues { .quantize(.init(groupSize: group, bits: $0)) })
  }

  private func tensors(_ model: Inkling2) -> [String: MLXArray] {
    Dictionary(uniqueKeysWithValues: model.parameters().flattened())
  }

  func testLoadsMixedPrecisionAttentionUnderTheModelPrefix() async throws {
    let bits = [
      "language_model.layers.0.self_attn.q_proj": 6,
      "language_model.layers.0.self_attn.k_proj": 8,
    ]
    let source = try source(settings(bits))
    let named = tensors(source).map { ("model.\($0)", $1) }
    let prefixed = bits.map { ("model.\($0)", $1) }
    try await expectLoad(
      Dictionary(uniqueKeysWithValues: named),
      settings(Dictionary(uniqueKeysWithValues: prefixed)),
      matches: source)
  }

  private func take(_ name: String, from weights: inout [String: MLXArray]) throws -> MLXArray {
    try XCTUnwrap(weights.removeValue(forKey: name), name)
  }

  private func fuseLoop(_ weights: inout [String: MLXArray]) throws {
    let queries = try take("language_model.message_input.query", from: &weights)
    for (index, layer) in loopLayers.enumerated() {
      var down = [MLXArray]()
      var gates = [MLXArray]()
      for gate in ["q", "k", "v", "mlp"] {
        let path = "language_model.layers.\(layer).\(gate)_message_gate"
        let pair = try take("\(path).down_proj.weight", from: &weights)
        down.append(pair.T.reshaped(2, hidden, -1))
        let gain = try take("\(path).message_gate_proj.weight", from: &weights)
        let forget = try take("\(path).forget_gate_proj.weight", from: &weights)
        gates.append(concatenated([gain, forget]).T)
      }
      weights["model.layers.\(layer).loop_down"] = stacked(down)
      weights["model.layers.\(layer).loop_gain_forget"] = stacked(gates)
      weights["model.layers.\(layer).loop_message.query"] = queries[index]
    }
  }

  func testLoadsFusedAttentionAndLoopControllers() async throws {
    let quantized = 8
    let tail = ["r_proj", "gate_proj", "sink_proj"]
    let local = ["q_proj", "k_proj", "v_proj"] + tail
    let paths = local.map { ("language_model.layers.0.self_attn.\($0)", quantized) }
    let source = try source(settings(Dictionary(uniqueKeysWithValues: paths)))
    var weights = tensors(source)
    func take(_ name: String) throws -> MLXArray { try self.take(name, from: &weights) }
    func fuse(_ layer: Int, _ name: String, _ parts: [String]) throws {
      let path = "language_model.layers.\(layer).self_attn"
      for suffix in ["weight", "scales", "biases"]
      where weights["\(path).\(parts[0]).\(suffix)"] != nil {
        weights["model.layers.\(layer).attn.\(name).\(suffix)"] = concatenated(
          try parts.map { try take("\(path).\($0).\(suffix)") })
      }
    }
    weights["model.embed.weight"] = try take("language_model.embed_tokens.weight")
    for layer in 0..<layers {
      let path = "language_model.layers.\(layer)"
      let target = "model.layers.\(layer)"
      if globalLayers.contains(layer) {
        try fuse(layer, "q_proj", ["q_proj"] + tail)
        for axis in ["k", "v"] {
          try fuse(layer, "\(axis)_proj", ["\(axis)_proj", "\(axis)_sconv.weight_proj"])
          weights["\(target).attn.\(axis)_static"] = try take(
            "\(path).self_attn.\(axis)_sconv.static_weight")
        }
      } else {
        try fuse(layer, "in_proj", local)
        for axis in ["k", "v"] {
          weights["\(target).attn.\(axis)_conv"] = try take(
            "\(path).self_attn.\(axis)_sconv.conv1d.weight"
          ).squeezed(axis: -1)
        }
        weights["\(target).attn_norm.weight"] = try take("\(path).input_layernorm.weight")
      }
      weights["\(target).attn_conv"] = try take(
        "\(path).post_attention_convolution.conv1d.weight"
      ).squeezed(axis: -1)
      weights["\(target).mlp.router_weight"] = try take("\(path).mlp.gate.weight")
      for name in weights.keys where name.hasPrefix("\(path).mlp.experts.") {
        let renamed = name.replacingOccurrences(of: path, with: target)
          .replacingOccurrences(of: "gate_up_proj", with: "w13")
          .replacingOccurrences(of: "down_proj", with: "w2")
        weights[renamed] = try take(name)
      }
    }
    try fuseLoop(&weights)
    try await expectLoad(
      weights, settings(["model.layers.0.attn.in_proj": quantized]), matches: source)
  }

  func testLoadsSplitExperts() async throws {
    let quantized = 8
    let projection = "layers.5.self_attn.k_sconv.weight_proj"
    let source = try source(settings(["language_model.\(projection)": quantized]))
    var weights = [String: MLXArray]()
    for (key, value) in tensors(source) {
      let name =
        "language_model."
        + key.replacingOccurrences(of: "language_model.", with: "model.")
        .replacingOccurrences(of: ".mlp.experts.", with: ".mlp.switch_mlp.")
        .replacingOccurrences(of: ".mlp.gate.weight", with: ".mlp.gate_weight")
        .replacingOccurrences(of: ".message_input.query", with: ".message_queries")
        .replacingOccurrences(
          of: ".q_message_gate.down_proj.weight", with: ".controllers.attn.down_weight"
        )
        .replacingOccurrences(of: ".global_scale", with: ".weight_scale_2")
      let tensor = name.hasSuffix(".weight_scale_2") ? value / nvfp4Scale : value
      guard name.contains(".gate_up_proj.") else {
        weights[name] = tensor
        continue
      }
      for (index, part) in ["gate_proj", "up_proj"].enumerated() {
        let path = name.replacingOccurrences(of: "gate_up_proj", with: part)
        if name.hasSuffix(".weight_scale_2") {
          weights[path] = tensor
        } else {
          weights[path] = tensor[0..., .stride(from: index, by: 2), 0...]
        }
      }
    }
    try await expectLoad(
      weights, settings(["language_model.model.\(projection)": quantized]), matches: source)
  }
}
