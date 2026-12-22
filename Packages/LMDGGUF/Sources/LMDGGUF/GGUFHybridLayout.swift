//
//  GGUFHybridLayout.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// Validate tensor names and dimensions without materializing model weights during inspection.
public struct GGUFHybridLayout: Sendable {
  public typealias Tensor = GGUFArchive.Tensor

  public struct Binding: Sendable {
    public let sources: [Tensor]
    public let destination: String
    public let shape: [Int]
    public let operation: Operation
  }

  public enum Operation: Sendable {
    case direct
    case valueRows(prefix: Int, width: Int)
    case valueColumns
    case decay
    case deltaTime
    case splitExperts
  }

  private let config: any GGUFHybridDimensions
  public var valueHeads: Int { config.linearNumValueHeads }
  public var firstEmbeddingLayer: Int? { (config as? any GGUFQwen4Dimensions)?.pleLayerIds.first }
  private let rowBudget: Int
  public private(set) var rotation: GGUFHadamard?
  private var source: [String: Tensor]
  public private(set) var bindings: [Binding] = []
  private let streamExperts: Bool
  private var includePrediction = false
  public private(set) var routedLayers: [GGUFExpertLayer] = []
  public private(set) var multipliers: [Int] = []
  public private(set) var sizes: [Int] = []
  public private(set) var buffers: [Tensor] = []

  public init(
    archive: GGUFArchive,
    metadata: GGUFQwenMetadata,
    config: any GGUFQwen4Dimensions,
    rowBudget: Int
  ) throws {
    self.config = config
    self.rowBudget = rowBudget
    streamExperts = archive.streamExperts
    source = archive.tensors
    let hidden = config.hiddenSize
    try weight("token_embd", "model.embed_tokens", [config.vocabSize, hidden])
    if !config.tieWordEmbeddings {
      try weight("output", "lm_head", [config.vocabSize, hidden])
    }
    try mixer("output_hc", "model.hyper_connection_mixer", config: config, final: true)
    for index in config.layerTypes.indices {
      let wire = "blk.\(index)"
      let layer = "model.layers.\(index)"
      try mixer("\(wire).hc_attn", "\(layer).attn_hyper_connection", config: config)
      try mixer("\(wire).hc_ffn", "\(layer).mlp_hyper_connection", config: config)
      if config.layerTypes[index] == "linear_attention" {
        try linear(wire, "\(layer).linear_attn")
      } else {
        try attention(
          wire,
          "\(layer).self_attn",
          heads: (config.numAttentionHeads, config.numKeyValueHeads),
          dim: config.headDim,
          indexer: config)
      }
      try experts(wire, "\(layer).mlp")
      if config.pleLayerIds.contains(index + 1) {
        try embedding(wire, "\(layer).ple", metadata, config: config)
      }
    }
    if let extra = source.keys.min() {
      throw GGUFError("Unexpected Qwen4 tensor \(extra).")
    }
  }

  public init(
    archive: GGUFArchive,
    config: any GGUFQwen35Dimensions,
    rowBudget: Int,
    includePrediction: Bool,
    dedicated: Bool
  ) throws {
    self.includePrediction = includePrediction
    self.config = config
    self.rowBudget = rowBudget
    streamExperts = archive.streamExperts
    rotation = try GGUFHadamard(archive: archive)
    source = archive.tensors
    guard let dim = config.headDim else { throw GGUFError("Missing Qwen3.5 head dimension.") }
    let hidden = config.hiddenSize
    let root = "language_model.model"
    try weight("token_embd", "\(root).embed_tokens", [config.vocabularySize, hidden])
    if !config.tieWordEmbeddings {
      try weight("output", "language_model.lm_head", [config.vocabularySize, hidden])
    }
    try weight("output_norm", "\(root).norm", [hidden])
    var types = config.resolvedLayerTypes
    if config.mtpNumHiddenLayers == 1 {
      types.append("full_attention")
      try prediction(config: config, dedicated: dedicated)
    }
    for (index, type) in types.enumerated() {
      let wire = "blk.\(index)"
      let layer = index == config.hiddenLayers ? "mtp.layers.0" : "\(root).layers.\(index)"
      try weight("\(wire).attn_norm", "\(layer).input_layernorm", [hidden])
      try weight("\(wire).post_attention_norm", "\(layer).post_attention_layernorm", [hidden])
      if type == "linear_attention" {
        try linear(wire, "\(layer).linear_attn")
      } else {
        try attention(
          wire,
          "\(layer).self_attn",
          heads: (config.attentionHeads, config.kvHeads),
          dim: dim,
          indexer: nil)
      }
      if config.numExperts > 0 {
        try experts(wire, "\(layer).mlp")
      } else {
        let width = config.intermediateSize
        for key in ["gate", "up", "down"] {
          let shape = key == "down" ? [hidden, width] : [width, hidden]
          try weight("\(wire).ffn_\(key)", "\(layer).mlp.\(key)_proj", shape)
        }
      }
    }
    if let extra = source.keys.min() {
      throw GGUFError("Unexpected Qwen3.5 tensor \(extra).")
    }
    if rotation != nil {
      reserveSignVectors()
    }
  }

  private mutating func prediction(config: any GGUFQwen35Dimensions, dedicated: Bool) throws {
    let hidden = config.hiddenSize
    let pair = 2
    let next = "blk.\(config.hiddenLayers).nextn"
    try weight("\(next).eh_proj", "mtp.fc", [hidden, pair * hidden])
    try weight("\(next).enorm", "mtp.pre_fc_norm_embedding", [hidden])
    try weight("\(next).hnorm", "mtp.pre_fc_norm_hidden", [hidden])
    try weight("\(next).shared_head_norm", "mtp.norm", [hidden])
    if dedicated {
      guard rotation == nil else {
        throw GGUFError("Prism requires shared Qwen3.5 prediction embeddings.")
      }
      try weight(
        "\(next).embed_tokens", "mtp.embed_tokens", [config.vocabularySize, hidden])
    }
  }

  private mutating func reserveSignVectors() {
    for draft in [false, true] {
      let widths = Set(
        bindings.compactMap { binding -> Int? in
          guard binding.destination.hasPrefix("mtp.") == draft,
            binding.sources.first?.storage.affineBits != nil
          else { return nil }
          return binding.shape.last
        })
      for width in widths {
        buffers.append(Tensor(shape: [width], storage: .f32, data: Data()))
      }
    }
  }

}

// MARK: - GGUFHybridLayout

extension GGUFHybridLayout {
  private mutating func consume(_ name: String, shape: [Int]) throws -> Tensor {
    guard let value = source.removeValue(forKey: name) else {
      throw GGUFError("Missing Qwen tensor \(name).")
    }
    if value.shape == shape { return value }
    if let config = config as? any GGUFQwen4Dimensions,
      shape.count == 1, value.shape == [config.hcCount, config.hiddenSize],
      shape == [config.width], value.storage.affineBits == nil
    {
      return Tensor(shape: shape, storage: value.storage, data: value.data)
    }
    throw GGUFError("Expected \(name) with shape \(shape), got \(value.shape).")
  }

  private mutating func bind(
    _ sources: [Tensor],
    _ name: String,
    _ shape: [Int],
    _ operation: Operation = .direct
  ) throws {
    guard let first = sources.first, sources.allSatisfy({ $0.storage == first.storage }) else {
      throw GGUFError("Incompatible storage for \(name).")
    }
    if streamExperts, !includePrediction, name.hasPrefix("mtp.") { return }
    let inputOnly =
      name.contains(".ngram_embedding.") || name == "mtp.embed_tokens"
      || (name.hasSuffix(".embed_tokens") && !config.tieWordEmbeddings)
    let tensor = try inputOnly ? first.inputRows(budget: rowBudget) : first
    bindings.append(
      Binding(
        sources: inputOnly ? [tensor] : sources,
        destination: name,
        shape: shape,
        operation: operation))
    let buffer = Tensor(
      shape: shape,
      storage: tensor.storage,
      data: Data(),
      rowCapacity: tensor.rowCapacity,
      ngramHead: name.contains(".ngram_embedding."))
    buffers.append(buffer)
    if case .splitExperts = operation { buffers.append(buffer) }
  }

  private mutating func weight(
    _ wire: String,
    _ name: String,
    _ shape: [Int],
    _ operation: Operation = .direct
  ) throws {
    let tensor = try consume("\(wire).weight", shape: shape)
    try bind([tensor], name, shape, operation)
  }

  private mutating func mixer(
    _ wire: String, _ name: String, config: any GGUFQwen4Dimensions, final: Bool = false
  ) throws {
    let width = config.width
    let rank = config.hcLowrank
    try weight("\(wire)_norm", "\(name).hc_norm", [width])
    try weight("\(wire)_up", "\(name).input_mix_weight_up", [width, rank])
    let down = "\(name).input_mix_weight_down"
    if final {
      try weight("\(wire)_down", down, [rank, width])
    } else if source["\(wire)_down_inject.weight"] != nil {
      try weight("\(wire)_down_inject", down, [rank + config.hcCount, width])
    } else {
      let left = try consume("\(wire)_down.weight", shape: [rank, width])
      let right = try consume("\(wire)_inject.weight", shape: [config.hcCount, width])
      try bind([left, right], down, [rank + config.hcCount, width])
    }
  }

  private mutating func attention(
    _ wire: String,
    _ name: String,
    heads count: (query: Int, key: Int),
    dim: Int,
    indexer: (any GGUFQwen4Dimensions)?
  ) throws {
    let heads = count.query * dim
    let pair = 2
    let kv = count.key * dim
    let hidden = config.hiddenSize
    try weight("\(wire).attn_q", "\(name).q_proj", [pair * heads, hidden])
    try weight("\(wire).attn_k", "\(name).k_proj", [kv, hidden])
    try weight("\(wire).attn_v", "\(name).v_proj", [kv, hidden])
    try weight("\(wire).attn_output", "\(name).o_proj", [hidden, heads])
    for key in ["q", "k"] {
      try weight("\(wire).attn_\(key)_norm", "\(name).\(key)_norm", [dim])
    }
    guard let config = indexer else { return }
    for key in ["q", "k"] {
      try weight(
        "\(wire).indexer.\(key)_norm",
        "\(name).indexer.\(key)_layernorm",
        [config.indexerHeadDim])
    }
    let querySize = config.indexerNHeads * config.indexerHeadDim
    let keySize = config.indexerHeadDim
    let query = try consume("\(wire).indexer.q_proj.weight", shape: [querySize, hidden])
    let key = try consume("\(wire).indexer.k_proj.weight", shape: [keySize, hidden])
    try bind([query, key], "\(name).indexer.index_qk_proj", [querySize + keySize, hidden])
  }

  private mutating func pair(
    _ wire: String,
    _ merged: String,
    _ keys: (String, String),
    _ rows: Int,
    _ extra: Int
  ) throws -> (Tensor, Tensor) {
    let width = config.hiddenSize
    if source["\(wire).\(merged).weight"] != nil {
      let input = try consume("\(wire).\(merged).weight", shape: [rows + extra, width])
      return (
        try input.rows(start: 0, count: rows), try input.rows(start: rows, count: extra)
      )
    }
    return (
      try consume("\(wire).\(keys.0).weight", shape: [rows, width]),
      try consume("\(wire).\(keys.1).weight", shape: [extra, width])
    )
  }

  private mutating func linear(_ wire: String, _ name: String) throws {
    let hidden = config.hiddenSize
    let rows = config.linearNumValueHeads
    let width = config.linearValueHeadDim
    let projections = 2
    let qk = projections * config.linearNumKeyHeads * config.linearKeyHeadDim
    let values = rows * width
    let channels = qk + values
    let (qkv, gate) = try pair(wire, "attn_qkv_gate", ("attn_qkv", "attn_gate"), channels, values)
    let (beta, alpha) = try pair(wire, "ssm_beta_alpha", ("ssm_beta", "ssm_alpha"), rows, rows)
    let reorder = Operation.valueRows(prefix: qk, width: width)
    try bind([qkv], "\(name).in_proj_qkv", qkv.shape, reorder)
    try bind([gate], "\(name).in_proj_z", gate.shape, .valueRows(prefix: 0, width: width))
    try bind([alpha], "\(name).in_proj_a", alpha.shape, .valueRows(prefix: 0, width: 1))
    try bind([beta], "\(name).in_proj_b", beta.shape, .valueRows(prefix: 0, width: 1))
    let conv = try consume(
      "\(wire).ssm_conv1d.weight", shape: [channels, config.linearConvKernelDim])
    try bind([conv], "\(name).conv1d", conv.shape + [1], reorder)
    let decay = try consume("\(wire).ssm_a", shape: [rows])
    guard decay.storage == .f32 else { throw GGUFError("Expected Float32 \(wire).ssm_a.") }
    try bind([decay], "\(name).A_log", [rows], .decay)
    let time = try consume("\(wire).ssm_dt.bias", shape: [rows])
    try bind([time], "\(name).dt_bias", [rows], .deltaTime)
    try weight("\(wire).ssm_norm", "\(name).norm", [width])
    // Prism groups the input columns of ssm_out only. The other GDN tensors use GGML order.
    try weight(
      "\(wire).ssm_out",
      "\(name).out_proj",
      [hidden, values],
      rotation == nil ? .valueColumns : .direct)
  }

}

// MARK: - GGUFHybridLayout

extension GGUFHybridLayout {
  private mutating func experts(_ wire: String, _ name: String) throws {
    let hidden = config.hiddenSize
    let count = config.numExperts
    let width = config.moeIntermediateSize
    let shared = config.sharedExpertIntermediateSize
    try weight("\(wire).ffn_gate_inp", "\(name).gate", [count, hidden])
    let sharedGate = try consume("\(wire).ffn_gate_inp_shexp.weight", shape: [hidden])
    try bind([sharedGate], "\(name).shared_expert_gate", [1, hidden])
    let shape = [count, width, hidden]
    let projections = 2
    let fused = source["\(wire).ffn_gate_up_exps.weight"] != nil
    let gate = try consume(
      fused ? "\(wire).ffn_gate_up_exps.weight" : "\(wire).ffn_gate_exps.weight",
      shape: fused ? [count, projections * width, hidden] : shape)
    let up = try fused ? gate : consume("\(wire).ffn_up_exps.weight", shape: shape)
    let down = try consume("\(wire).ffn_down_exps.weight", shape: [count, hidden, width])
    if streamExperts, !(includePrediction && name.hasPrefix("mtp.")) {
      // A Qwen3.5 file can contain a prediction head even when the target runs without it.
      if !name.hasPrefix("mtp.") {
        routedLayers.append(
          try GGUFExpertLayer(
            gate: gate,
            up: up,
            down: down,
            fused: fused,
            hidden: hidden,
            width: width))
      }
    } else {
      if fused {
        try bind([gate], "\(name).switch_mlp", shape, .splitExperts)
      } else {
        try bind([gate], "\(name).switch_mlp.gate_proj", shape)
        try bind([up], "\(name).switch_mlp.up_proj", shape)
      }
      try bind([down], "\(name).switch_mlp.down_proj", down.shape)
    }
    for key in ["gate", "up", "down"] {
      let sharedShape = key == "down" ? [hidden, shared] : [shared, hidden]
      try weight("\(wire).ffn_\(key)_shexp", "\(name).shared_expert.\(key)_proj", sharedShape)
    }
  }

  private mutating func embedding(
    _ wire: String,
    _ name: String,
    _ metadata: GGUFQwenMetadata,
    config: any GGUFQwen4Dimensions
  )
    throws
  {
    let width = config.width
    let hidden = config.hiddenSize
    try weight("\(wire).ple_key", "\(name).key_proj", [width, hidden])
    try weight("\(wire).ple_value", "\(name).value_proj", [hidden, hidden])
    for kind in ["key", "query", "conv"] {
      try weight("\(wire).ple_norm_\(kind)", "\(name).norm_\(kind)", [width])
    }
    let kernel = config.pleConvKernelSize
    let key = "\(wire).ple_conv1d.weight"
    let kernelRank = 3
    let matrixRank = 2
    let shape = source[key]?.shape.count == kernelRank ? [width, 1, kernel] : [width, kernel]
    let conv = try consume(key, shape: shape)
    try bind([conv], "\(name).conv1d", [width, kernel, 1])
    sizes = try metadata.array("ple.head_vocab_sizes")
    let offsets = try metadata.array("ple.head_offsets")
    multipliers = try metadata.array("ple.layer_multipliers")
    guard let table = source.removeValue(forKey: "per_layer_token_embd.weight"),
      table.shape.count == matrixRank, table.shape[1] == hidden / sizes.count,
      offsets.count == sizes.count, multipliers.count == config.ngramSize
    else { throw GGUFError("Invalid Qwen4 PLE table or hash metadata.") }
    var offset = 0
    for (index, size) in sizes.enumerated() {
      guard offsets[index] == offset else {
        throw GGUFError("Non-contiguous Qwen4 n-gram head offsets.")
      }
      let head = try table.rows(start: offset, count: size)
      try bind([head], "\(name).ple_embedding.ngram_embedding.\(index)", head.shape)
      offset += size
    }
  }

  public func adapterShape(_ path: String) -> [Int]? {
    guard rotation == nil,
      let binding = bindings.first(where: { binding in
        binding.destination == path || binding.destination == "language_model." + path
      })
    else { return nil }
    return binding.shape
  }

  // GGML tiles value heads across key groups. Native MLX groups all values of one key together.
  public func order(count: Int, prefix: Int, dim: Int) throws -> [Int32]? {
    let keys = config.linearNumKeyHeads
    let ratio = config.linearNumValueHeads / keys
    guard keys > 1, ratio > 1 else { return nil }
    guard dim > 0, count == prefix + config.linearNumValueHeads * dim else {
      throw GGUFError("Qwen value heads cross packed group boundaries.")
    }
    var order = Array(0..<prefix)
    for key in 0..<keys {
      for group in 0..<ratio {
        let start = prefix + (group * keys + key) * dim
        order.append(contentsOf: start..<start + dim)
      }
    }
    return order.map(Int32.init)
  }
}

// MARK: - GGUFArchive.Tensor

extension GGUFArchive.Tensor {
  func rows(start: Int, count: Int) throws -> Self {
    let matrixRank = 2
    guard shape.count == matrixRank, start >= 0, count > 0, start <= shape[0] - count else {
      throw GGUFError("Invalid Qwen tensor row range.")
    }
    let stride = data.count / shape[0]
    let begin = data.startIndex + start * stride
    return Self(
      shape: [count, shape[1]],
      storage: storage,
      data: data[begin..<begin + count * stride]
    )
  }
}
