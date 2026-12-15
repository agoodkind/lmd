//
//  Qwen35PartitionConfiguration.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "Qwen35PartitionConfiguration")

public struct Qwen35PartitionConfiguration: Sendable {
  private struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) { errorDescription = message }
  }

  private struct Rotary: Decodable, Sendable {
    let type: String?
    let ropeType: String?
    let ropeTheta: Float?
    let partialRotaryFactor: Float?

    func validate() throws {
      for name in [type, ropeType].compactMap(\.self) where name != "default" {
        throw Invalid("Use default Qwen3.5 rotary embeddings.")
      }
    }
  }

  private struct Flag: Decodable, Sendable {
    let enabled: Bool

    init(from decoder: Decoder) throws {
      enabled = try decoder.singleValueContainer().decode(Bool.self)
    }
  }

  private struct Metadata: Decodable, Sendable {
    let modelType: String?
    let architectures: [String]?
    let numHiddenLayers: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let vocabSize: Int
    let headDim: Int?
    let layerTypes: [String]?
    let fullAttentionInterval: Int?
    let hiddenAct: String?
    let numExperts: Int?
    let numExpertsPerTok: Int?
    let attnOutputGate: Flag?
    let attentionBias: Flag?
    let mlpBias: Flag?
    let ropeTraditional: Flag?
    let useSlidingWindow: Flag?
    let maxPositionEmbeddings: Int?
    let tieWordEmbeddings: Flag?
    let rmsNormEps: Float?
    let ropeParameters: Rotary?
    let ropeScaling: Rotary?
    let ropeTheta: Float?
    let partialRotaryFactor: Float?

    func validate() throws {
      try Qwen35PartitionConfiguration.validateFamily(modelType, architectures)
      guard (numExperts ?? 0) == 0, (numExpertsPerTok ?? 0) == 0,
        hiddenAct == nil || hiddenAct == "silu",
        attnOutputGate?.enabled != false, attentionBias?.enabled != true, mlpBias?.enabled != true,
        useSlidingWindow?.enabled != true, ropeTraditional?.enabled != true
      else { throw Invalid("Use dense Qwen3.5 with gated attention and bias-free SiLU layers.") }
      try ropeParameters?.validate()
      try ropeScaling?.validate()
      let dimensions = [
        numHiddenLayers, hiddenSize, intermediateSize, numAttentionHeads, numKeyValueHeads,
        vocabSize, maxPositionEmbeddings ?? 1,
      ]
      guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        numAttentionHeads.isMultiple(of: numKeyValueHeads)
      else { throw Invalid("Check the Qwen3.5 decoder dimensions.") }
    }

    func schedule() throws -> [String] {
      if let layerTypes {
        guard layerTypes.count == numHiddenLayers,
          layerTypes.allSatisfy({ $0 == "linear_attention" || $0 == "full_attention" })
        else { throw Invalid("Provide one linear_attention or full_attention entry per layer.") }
        return layerTypes
      }
      let defaultInterval = 4
      let interval = fullAttentionInterval ?? defaultInterval
      // Bound the allocation before expanding a schedule from checkpoint metadata.
      guard interval > 0, numHiddenLayers <= UInt16.max else {
        throw Invalid("Check the Qwen3.5 layer count and full_attention_interval.")
      }
      return (1...numHiddenLayers).map { index in
        index.isMultiple(of: interval) ? "full_attention" : "linear_attention"
      }
    }
  }

  private struct Recurrent: Decodable, Sendable {
    let linearNumKeyHeads: Int
    let linearNumValueHeads: Int
    let linearKeyHeadDim: Int
    let linearValueHeadDim: Int
    let linearConvKernelDim: Int

    func validate() throws {
      let dimensions = [
        linearNumKeyHeads, linearNumValueHeads, linearKeyHeadDim, linearValueHeadDim,
        linearConvKernelDim,
      ]
      guard dimensions.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        linearNumValueHeads.isMultiple(of: linearNumKeyHeads), linearConvKernelDim > 1
      else { throw Invalid("Check the Qwen3.5 recurrent heads and convolution kernel.") }
      let keys = Int128(linearNumKeyHeads) * Int128(linearKeyHeadDim)
      let values = Int128(linearNumValueHeads) * Int128(linearValueHeadDim)
      let pairs: Int128 = 2
      let fused = pairs * (keys + values + Int128(linearNumValueHeads))
      guard fused <= Int32.max else { throw Invalid("The fused projection is too wide.") }
    }
  }

  private struct Settings: Encodable, Sendable {
    let modelType = PartitionArchitecture.qwen35.rawValue
    let hiddenAct = "silu"
    let layerTypes: [String]
    let headDim: Int
    let maxPositionEmbeddings: Int
    let rmsNormEps: Float
    let ropeTheta: Float
    let partialRotaryFactor: Float
    let tieWordEmbeddings: Bool

    init(_ model: Metadata) throws {
      let defaultTheta: Float = 100_000
      let defaultFraction: Float = 0.25
      let defaultContext = 131_072
      let defaultEpsilon: Float = 1e-6
      layerTypes = try model.schedule()
      headDim = model.headDim ?? model.hiddenSize / model.numAttentionHeads
      maxPositionEmbeddings = model.maxPositionEmbeddings ?? defaultContext
      rmsNormEps = model.rmsNormEps ?? defaultEpsilon
      tieWordEmbeddings = model.tieWordEmbeddings?.enabled ?? false
      if let rope = model.ropeParameters {
        ropeTheta = rope.ropeTheta ?? defaultTheta
        partialRotaryFactor = rope.partialRotaryFactor ?? defaultFraction
      } else {
        ropeTheta = model.ropeTheta ?? defaultTheta
        partialRotaryFactor = model.partialRotaryFactor ?? defaultFraction
      }
      let pair = 2
      guard headDim > 0, headDim <= Int32.max, headDim.isMultiple(of: pair),
        model.numAttentionHeads <= Int(Int32.max) / headDim / pair,
        rmsNormEps > 0, ropeTheta > 0, partialRotaryFactor > 0, partialRotaryFactor <= 1
      else { throw Invalid("Check Qwen3.5 query, normalization and rotary dimensions.") }
      let rotated = Int(Float(headDim) * partialRotaryFactor)
      guard rotated > 0, rotated.isMultiple(of: pair) else {
        throw Invalid("Use an even positive rotary width for Qwen3.5.")
      }
    }
  }

  private let model: Metadata
  private let recurrent: Recurrent?
  private let settings: Settings

  /// Supply the flat text configuration from PartitionArchitecture.validatedConfiguration.
  public init(configuration: Data) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    model = try decoder.decode(Metadata.self, from: configuration)
    try model.validate()
    settings = try Settings(model)
    if settings.layerTypes.contains("linear_attention") {
      let dimensions = try decoder.decode(Recurrent.self, from: configuration)
      try dimensions.validate()
      recurrent = dimensions
    } else {
      recurrent = nil
    }
    let count = model.numHiddenLayers
    log.debug("cluster.hybrid_configured layers=\(count, privacy: .public)")
  }

  private static func validateFamily(_ type: String?, _ architectures: [String]?) throws {
    let supported = [
      "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3_5TextModel", "Qwen3_5Model",
    ]
    guard type == nil || type == "qwen3_5" || type == PartitionArchitecture.qwen35.rawValue,
      architectures?.allSatisfy(supported.contains) != false
    else { throw Invalid("Select a dense Qwen3.5 text checkpoint.") }
  }

  public static func textPath(_ path: String) -> String {
    if path.hasPrefix("model.language_model.") {
      return "model." + path.dropFirst("model.language_model.".count)
    }
    if path.hasPrefix("language_model.") { return String(path.dropFirst("language_model.".count)) }
    return path
  }

  /// Reuse the same unpacked dimensions for the inventory and the worker.
  public func layerShapes(_ index: Int) throws -> [String: [Int]] {
    guard settings.layerTypes.indices.contains(index) else {
      throw Invalid("Choose a layer in the Qwen3.5 schedule.")
    }
    let hidden = model.hiddenSize
    let inner = model.intermediateSize
    var result = [
      "input_layernorm.weight": [hidden],
      "post_attention_layernorm.weight": [hidden],
      "mlp.up_proj.weight": [inner, hidden],
      "mlp.gate_proj.weight": [inner, hidden],
      "mlp.down_proj.weight": [hidden, inner],
    ]
    if settings.layerTypes[index] == "linear_attention", let recurrent {
      let heads = recurrent.linearNumValueHeads
      let values = heads * recurrent.linearValueHeadDim
      let queryAndKey = 2
      let channels = queryAndKey * recurrent.linearNumKeyHeads * recurrent.linearKeyHeadDim + values
      result["linear_attn.in_proj_qkv.weight"] = [channels, hidden]
      result["linear_attn.in_proj_z.weight"] = [values, hidden]
      result["linear_attn.in_proj_a.weight"] = [heads, hidden]
      result["linear_attn.in_proj_b.weight"] = [heads, hidden]
      result["linear_attn.out_proj.weight"] = [hidden, values]
      result["linear_attn.conv1d.weight"] = [channels, recurrent.linearConvKernelDim, 1]
      result["linear_attn.norm.weight"] = [recurrent.linearValueHeadDim]
      result["linear_attn.A_log"] = [heads]
      result["linear_attn.dt_bias"] = [heads]
    } else {
      let width = settings.headDim
      let query = model.numAttentionHeads * width
      let keys = model.numKeyValueHeads * width
      let queryAndGate = 2
      result["self_attn.q_proj.weight"] = [queryAndGate * query, hidden]
      result["self_attn.k_proj.weight"] = [keys, hidden]
      result["self_attn.v_proj.weight"] = [keys, hidden]
      result["self_attn.o_proj.weight"] = [hidden, query]
      result["self_attn.q_norm.weight"] = [width]
      result["self_attn.k_norm.weight"] = [width]
    }
    return result
  }
}

// MARK: - Qwen35PartitionConfiguration

extension Qwen35PartitionConfiguration {
  private struct Family: Decodable {
    let modelType: String
    let architectures: [String]?
  }

  static func normalize<Field: Codable>(_ data: Data, preserving _: Field.Type) throws -> Data {
    let raw = JSONDecoder()
    let encoder = JSONEncoder()
    let root = try raw.decode([String: Field?].self, from: data).compactMapValues(\.self)
    var fields = root
    if let text = root["text_config"] {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let family = try decoder.decode(Family.self, from: data)
      try validateFamily(family.modelType, family.architectures)
      fields = try raw.decode([String: Field?].self, from: encoder.encode(text))
        .compactMapValues(\.self)
      for key in ["tie_word_embeddings", "eos_token_id", "dtype", "torch_dtype"]
      where fields[key] == nil {
        fields[key] = root[key]
      }
    }
    for key in ["quantization", "quantization_config"] {
      guard let block = root[key] ?? fields[key] else { continue }
      let values = try raw.decode([String: Field].self, from: encoder.encode(block))
      var normalized = [String: Field]()
      for (path, value) in values {
        let name = textPath(path)
        guard normalized.updateValue(value, forKey: name) == nil else {
          throw Invalid("Duplicate Qwen3.5 quantization settings for \(name).")
        }
      }
      fields[key] = try raw.decode(Field.self, from: encoder.encode(normalized))
    }
    let model = try Self(configuration: encoder.encode(fields))
    let defaults = JSONEncoder()
    defaults.keyEncodingStrategy = .convertToSnakeCase
    let values = try raw.decode([String: Field].self, from: defaults.encode(model.settings))
    fields.merge(values) { _, normalized in normalized }
    fields["rope_parameters"] = nil
    fields["rope_scaling"] = nil
    return try encoder.encode(fields)
  }
}
