//
//  ClefHead.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts oMLX 0.8.6rc1 models/clef.py under Apache-2.0.

import Foundation
import MLX
import MLXNN

/// Clef's joint head reads normalized prompt states and output embeddings for each option.
struct ClefHead {
  private static let residualFeatures = 4
  private static let fieldKinds = 3
  private static let maximumScale: Float = 100
  private static let minimumNorm: Float = 1e-12
  private static let minimumDenominator: Float = 1e-8

  struct Configuration: Codable, Sendable {
    let hiddenSize: Int
    let width: Int
    let routingLayers: Int
    let layers: Int
    let heads: Int
    let feedforward: Int

    enum CodingKeys: String, CodingKey {
      case hiddenSize = "hidden_size"
      case routingLayers = "routing_layers"
      case width, layers, heads, feedforward
    }
  }

  private struct Norm {
    private static let epsilon: Float = 1e-5

    let weight: MLXArray
    let bias: MLXArray

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      MLXFast.layerNorm(input, weight: weight, bias: bias, eps: Self.epsilon)
    }
  }

  private struct MLP {
    let first: Linear
    let last: Linear

    func callAsFunction(_ input: MLXArray) -> MLXArray {
      last(MLXNN.gelu(first(input)))
    }
  }

  private struct Attention {
    static let projections = 3
    private static let valueIndex = 2
    private static let headAxis = 2
    private static let widthAxis = 3

    let heads: Int
    let weights: [MLXArray]
    let biases: [MLXArray]
    let output: Linear

    func callAsFunction(_ queries: MLXArray, memory: MLXArray) -> MLXArray {
      func project(_ x: MLXArray, _ index: Int) -> MLXArray {
        let value = matmul(x, weights[index].transposed()) + biases[index]
        return value.reshaped(1, x.dim(1), heads, -1).transposed(
          0, Self.headAxis, 1, Self.widthAxis)
      }
      let query = project(queries, 0)
      let attended = MLXFast.scaledDotProductAttention(
        queries: query,
        keys: project(memory, 1),
        values: project(memory, Self.valueIndex),
        scale: 1 / sqrt(Float(query.dim(-1))),
        mask: .none)
      return output(
        attended.transposed(0, Self.headAxis, 1, Self.widthAxis).reshaped(1, queries.dim(1), -1))
    }
  }

  private struct Evidence {
    let queryNorm: Norm
    let memoryNorm: Norm
    let attention: Attention
    let feedforwardNorm: Norm
    let feedforward: MLP

    func callAsFunction(_ queries: MLXArray, memory: MLXArray) -> MLXArray {
      let routed = queries + attention(queryNorm(queries), memory: memoryNorm(memory))
      return routed + feedforward(feedforwardNorm(routed))
    }
  }

  private struct Decoder {
    let first: Norm
    let second: Norm
    let third: Norm
    let selfAttention: Attention
    let crossAttention: Attention
    let feedforward: MLP

    func callAsFunction(_ input: MLXArray, memory: MLXArray) -> MLXArray {
      let normalized = first(input)
      let fields = input + selfAttention(normalized, memory: normalized)
      let routed = fields + crossAttention(second(fields), memory: memory)
      return routed + feedforward(third(routed))
    }
  }

  /// Validate the packed PyTorch tensors before constructing layers or splitting Q, K and V.
  private final class Reader {
    let config: Configuration
    var weights: [String: MLXArray]
    var checks = [MLXArray]()

    init(_ config: Configuration, weights: [String: MLXArray]) {
      self.config = config
      self.weights = weights
    }

    func tensor(_ name: String, _ shape: [Int]) throws -> MLXArray {
      try Task.checkCancellation()
      guard let value = weights.removeValue(forKey: name), value.shape == shape,
        value.dtype.isFloatingPoint
      else {
        throw ScoringError(
          "model", "Expected floating-point Clef tensor \(name) with shape \(shape).")
      }
      let array = value.asType(.bfloat16)
      checks.append(all(isFinite(array)))
      return array
    }

    func finish() throws {
      if let extra = weights.keys.min() {
        throw ScoringError("model", "Unexpected Clef tensor \(extra).")
      }
      let valid = all(stacked(checks))
      try checkedEval(valid)
      guard valid.item(Bool.self) else {
        throw ScoringError("model", "Clef requires finite weights.")
      }
    }

    func norm(_ name: String, width: Int) throws -> Norm {
      try Norm(weight: tensor(name + ".weight", [width]), bias: tensor(name + ".bias", [width]))
    }

    func linear(_ name: String, _ input: Int, _ output: Int, bias: Bool = true) throws -> Linear {
      let weight = try tensor(name + ".weight", [output, input])
      let offset = bias ? try tensor(name + ".bias", [output]) : nil
      return Linear(weight: weight, bias: offset)
    }

    func projection(_ name: String) throws -> Linear {
      try linear(name + "_projection", config.hiddenSize, config.width, bias: false)
    }

    func attention(_ name: String) throws -> Attention {
      let width = config.width
      let weight = try tensor(name + ".in_proj_weight", [Attention.projections * width, width])
      let bias = try tensor(name + ".in_proj_bias", [Attention.projections * width])
      return try Attention(
        heads: config.heads,
        weights: weight.split(parts: Attention.projections),
        biases: bias.split(parts: Attention.projections),
        output: linear(name + ".out_proj", width, width))
    }

    func evidence(_ index: Int) throws -> Evidence {
      let path = "evidence_layers.\(index)."
      let width = config.width
      return try Evidence(
        queryNorm: norm(path + "query_norm", width: width),
        memoryNorm: norm(path + "memory_norm", width: width),
        attention: attention(path + "attention"),
        feedforwardNorm: norm(path + "feedforward_norm", width: width),
        feedforward: MLP(
          first: linear(path + "feedforward.0", width, config.feedforward),
          last: linear(path + "feedforward.3", config.feedforward, width)))
    }

    func decoder(_ index: Int) throws -> Decoder {
      let path = "layers.\(index)."
      let width = config.width
      return try Decoder(
        first: norm(path + "norm1", width: width),
        second: norm(path + "norm2", width: width),
        third: norm(path + "norm3", width: width),
        selfAttention: attention(path + "self_attn"),
        crossAttention: attention(path + "multihead_attn"),
        feedforward: MLP(
          first: linear(path + "linear1", width, config.feedforward),
          last: linear(path + "linear2", config.feedforward, width)))
    }
  }

  private let hiddenNorm: Norm
  private let memoryProjection: Linear
  private let questionProjection: Linear
  private let optionQuestion: Linear
  private let globalProjection: Linear
  private let optionContext: Linear
  private let optionLexical: Linear
  private let typeEmbedding: MLXArray
  private let evidence: [Evidence]
  private let summaryNorm: Norm
  private let layers: [Decoder]
  private let fieldNorm: Norm
  private let optionNorm: Norm
  private let residual: MLP
  private let priorScale: MLXArray
  private let jointScale: MLXArray
  private let gate: MLXArray

  init(config: Configuration, weights: [String: MLXArray], hiddenSize: Int) throws {
    let width = config.width
    guard config.hiddenSize == hiddenSize, hiddenSize > 0, width > 0,
      width <= Int.max / Self.residualFeatures,
      config.heads > 0, width.isMultiple(of: config.heads), config.feedforward > 0,
      (0...weights.count).contains(config.routingLayers),
      (0...weights.count).contains(config.layers)
    else {
      throw ScoringError("model", "Check Clef head dimensions, layer counts and backbone width.")
    }
    let reader = Reader(config, weights: weights)
    hiddenNorm = try reader.norm("hidden_norm", width: hiddenSize)
    memoryProjection = try reader.projection("memory")
    questionProjection = try reader.projection("question")
    optionQuestion = try reader.projection("option_question")
    globalProjection = try reader.projection("global")
    optionContext = try reader.projection("option_context")
    optionLexical = try reader.projection("option_lexical")
    typeEmbedding = try reader.tensor("type_embedding.weight", [Self.fieldKinds, width])
    evidence = try (0..<config.routingLayers).map(reader.evidence)
    summaryNorm = try reader.norm("option_summary_norm", width: width)
    layers = try (0..<config.layers).map(reader.decoder)
    fieldNorm = try reader.norm("field_norm", width: width)
    optionNorm = try reader.norm("option_norm", width: width)
    residual = try MLP(
      first: reader.linear("residual_scorer.0", Self.residualFeatures * width, width),
      last: reader.linear("residual_scorer.3", width, 1))
    let cap = log(Self.maximumScale)
    priorScale = try exp(minimum(reader.tensor("prior_logit_scale", []), cap))
    jointScale = try exp(minimum(reader.tensor("joint_logit_scale", []), cap))
    gate = try MLX.sigmoid(reader.tensor("residual_gate", []))
    try reader.finish()
  }

  private func unit(_ x: MLXArray) -> MLXArray {
    x / maximum(MLXLinalg.norm(x, axis: -1, keepDims: true), Self.minimumNorm)
  }

  func probabilities(hidden: MLXArray, lexical: [MLXArray], plan: ClefPlan) throws -> [[Double]] {
    let normalized = hiddenNorm(hidden)
    let memory = memoryProjection(normalized)[.newAxis]
    let global = normalized[-1]
    let questions = stacked(plan.fields.map { normalized[$0.span].mean(axis: 0) })
    var queries = [MLXArray]()
    for (index, field) in plan.fields.enumerated() {
      try Task.checkCancellation()
      let contexts = stacked(field.options.map { normalized[$0.span].mean(axis: 0) })
      let projected = optionContext(contexts) + optionLexical(lexical[index])
      queries.append(projected + optionQuestion(questions[index])[.newAxis])
    }
    var routed = concatenated(queries, axis: 0)[.newAxis]
    for layer in evidence {
      try Task.checkCancellation()
      routed = layer(routed, memory: memory)
      try checkedEval(routed)
    }

    let base = questionProjection(questions)
    let scale = sqrt(Float(routed.dim(-1)))
    var start = 0
    var options = [MLXArray]()
    var summaries = [MLXArray]()
    for (index, field) in plan.fields.enumerated() {
      let end = start + field.options.count
      let block = routed[0, start..<end]
      let weights = softmax(matmul(block, base[index]) / scale, axis: 0)
      summaries.append((weights[0..., .newAxis] * block).sum(axis: 0))
      options.append(block)
      start = end
    }
    let types = MLXArray(plan.fields.map(\.typeID))
    var fields = base + summaryNorm(stacked(summaries))
    fields = (fields + globalProjection(global)[.newAxis] + typeEmbedding[types])[.newAxis]
    for layer in layers {
      try Task.checkCancellation()
      fields = layer(fields, memory: memory)
      try checkedEval(fields)
    }
    fields = fieldNorm(fields[0])

    var result = [[Double]]()
    for index in plan.fields.indices {
      try Task.checkCancellation()
      let anchor = unit(questions[index] + global)
      let prior = priorScale * matmul(unit(lexical[index]), anchor)
      let opts = optionNorm(options[index])
      let field = broadcast(fields[index][.newAxis], to: opts.shape)
      let denominator = MLXLinalg.norm(field, axis: -1) * MLXLinalg.norm(opts, axis: -1)
      let cosine = (field * opts).sum(axis: -1) / maximum(denominator, Self.minimumDenominator)
      let features = concatenated([field, opts, field * opts, abs(field - opts)], axis: -1)
      let logits = prior + gate * (jointScale * cosine + residual(features)[0..., 0])
      let probabilities = softmax(logits.asType(.float32), axis: 0)
      try checkedEval(probabilities)
      let values = probabilities.asArray(Float.self).map(Double.init)
      guard values.allSatisfy(\.isFinite) else {
        throw ScoringError("model", "Clef returned nonfinite scores.")
      }
      result.append(values)
    }
    return result
  }
}
