//
//  D3Readout.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "D3Readout")

// MARK: - D3Readout

/// Decision 3.0 assigns a code to each option in prompt order. Each row scores one code.
struct D3Readout: Sendable {
  static let rowCount = 255
  private static let batchedRank = 2
  private static let configurationFile = "decision_config.json"
  private static let weightFile = "readout.safetensors"

  private enum Attention: String, Decodable {
    case causal
    case noncausal = "noncausal_full_attention"
  }

  private struct Configuration: Decodable {
    let codes: [String]
    let tokenIDs: [Int]
    let attention: Attention
    let dtype: DType
    let temperature: Float

    enum CodingKeys: String, CodingKey {
      case formatID = "format_id"
      case version = "format_version"
      case attention = "attention_mode"
      case readout = "readout_dtype"
      case tokenIDs = "token_ids"
      case codes, temperature, pooling, prompt
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      guard try fields.decode(String.self, forKey: .formatID) == "d3-code-readout-v1",
        try fields.decode(Int.self, forKey: .version) == 1,
        try (!fields.contains(.prompt) || fields.decode(String.self, forKey: .prompt) == "d3"),
        try (!fields.contains(.pooling) || fields.decode(String.self, forKey: .pooling) == "last")
      else { throw ScoringError("model", "Expected a D3 v1 checkpoint with last-token pooling.") }
      codes = try fields.decode([String].self, forKey: .codes)
      tokenIDs = try fields.decode([Int].self, forKey: .tokenIDs)
      attention =
        fields.contains(.attention)
        ? try fields.decode(Attention.self, forKey: .attention) : .causal
      let precision =
        fields.contains(.readout) ? try fields.decode(String.self, forKey: .readout) : "float32"
      switch precision {
      case "float32": dtype = .float32
      case "bfloat16": dtype = .bfloat16
      default: throw ScoringError("model", "Use float32 or bfloat16 for the D3 readout.")
      }
      temperature =
        fields.contains(.temperature) ? try fields.decode(Float.self, forKey: .temperature) : 1
      guard temperature.isFinite, temperature > 0 else {
        throw ScoringError("model", "D3 requires a finite positive temperature.")
      }
    }
  }

  let codes: [String]
  private let modelID: ObjectIdentifier
  private let attention: Attention
  private let dtype: DType
  private let temperature: Float
  // ModelContainer serializes the forward pass. Keep immutable bytes across calls to perform.
  private let weights: Data

  static func loadIfPresent(in container: ModelContainer) async throws -> D3Readout? {
    try await container.perform { context in
      let readout: D3Readout?
      if case .directory(let directory) = context.configuration.id {
        readout = try loadIfPresent(
          directory: directory, model: context.model, tokenizer: context.tokenizer)
      } else {
        readout = nil
      }
      if readout == nil, let model = context.model as? MLXVLM.Qwen35, model.config.isHeadless {
        throw ScoringError(
          "model", "A headless Qwen3.5 checkpoint requires its D3 configuration and readout.")
      }
      return readout
    }
  }

  private struct Marker: Decodable {
    let formatID: String?

    enum CodingKeys: String, CodingKey {
      case formatID = "format_id"
    }
  }

  static func loadIfPresent(
    directory: URL, model backbone: any LanguageModel, tokenizer: any Tokenizer
  ) throws -> D3Readout? {
    let configURL = directory.appendingPathComponent(configurationFile)
    let weightURL = directory.appendingPathComponent(weightFile)
    guard FileManager.default.fileExists(atPath: configURL.path) else { return nil }
    let data = try Data(contentsOf: configURL)
    guard try JSONDecoder().decode(Marker.self, from: data).formatID == "d3-code-readout-v1" else {
      return nil
    }
    guard let model = backbone as? MLXVLM.Qwen35 else {
      throw ScoringError("model", "Decision 3.0 requires the Qwen3.5 vision backbone.")
    }
    let config = try JSONDecoder().decode(Configuration.self, from: data)
    let expected = try answerCodes(tokenizer)
    guard !expected.isEmpty, expected.map(\.code) == config.codes,
      expected.map(\.id) == config.tokenIDs,
      config.tokenIDs.allSatisfy({ identifier in
        (0..<model.config.textConfiguration.vocabularySize).contains(identifier)
      })
    else { throw ScoringError("model", "The D3 answer codes do not match this tokenizer.") }

    let hiddenSize = model.config.textConfiguration.hiddenSize
    guard let weight = try loadArrays(url: weightURL)["weight"], weight.dtype.isFloatingPoint,
      weight.shape == [rowCount, hiddenSize]
    else {
      throw ScoringError(
        "model", "D3 requires a floating-point weight of shape [255, \(hiddenSize)].")
    }
    let projection = weight.asType(config.dtype)
    let finite = all(isFinite(projection))
    try checkedEval(finite)
    guard finite.item(Bool.self) else {
      throw ScoringError("model", "The D3 readout contains nonfinite weights.")
    }
    return D3Readout(
      codes: config.codes,
      modelID: ObjectIdentifier(model),
      attention: config.attention,
      dtype: config.dtype,
      temperature: config.temperature,
      weights: projection.asData(access: .copy).data)
  }

  private static func answerCodes(_ tokenizer: any Tokenizer) throws -> [(code: String, id: Int)] {
    let prefixIDs = try tokenizer.applyChatTemplate(
      messages: [["role": "user", "content": "Choose an option."]],
      tools: nil,
      additionalContext: ["enable_thinking": false])
    let prefix = tokenizer.decode(tokenIds: prefixIDs, skipSpecialTokens: false)
    guard !prefixIDs.isEmpty, tokenizer.encode(text: prefix, addSpecialTokens: false) == prefixIDs
    else {
      throw ScoringError("model", "Cannot reconstruct the D3 assistant prefix for this tokenizer.")
    }
    let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".map(String.init)
    var seen = Set<Int>()
    var matched: [(code: String, id: Int)] = []
    for code in letters + letters.flatMap({ first in letters.map { first + $0 } }) {
      try Task.checkCancellation()
      let ids = tokenizer.encode(text: code, addSpecialTokens: false)
      guard ids.count == 1, let id = ids.first, !seen.contains(id),
        tokenizer.encode(text: prefix + code, addSpecialTokens: false) == prefixIDs + ids
      else { continue }
      seen.insert(id)
      matched.append((code, id))
      if matched.count == rowCount { break }
    }
    return matched
  }

  /// Supply one complete D3 prompt. Never split a noncausal attention layer across chunks.
  func probabilities(
    input: LMInput,
    optionCount: Int,
    model backbone: any LanguageModel,
    limit: Int? = nil,
    prefill: PrefillParameters = .init()
  ) throws -> [Double] {
    try Task.checkCancellation()
    guard let model = backbone as? MLXVLM.Qwen35, ObjectIdentifier(model) == modelID else {
      throw ScoringError("model", "Use the Qwen3.5 backbone that loaded this D3 readout.")
    }
    guard optionCount > 0, optionCount <= codes.count else {
      throw ScoringError(
        "criteria", "Provide one option per available D3 code, up to \(codes.count).")
    }
    let tokens = input.text.tokens
    let config = model.config.textConfiguration
    guard input.audio == nil, input.text.mask == nil, tokens.dtype.isInteger,
      tokens.ndim == 1 || (tokens.ndim == Self.batchedRank && tokens.dim(0) == 1),
      tokens.dim(-1) > 0, tokens.dim(-1) <= min(limit ?? Int.max, config.maxPositionEmbeddings)
    else { throw ScoringError("state", "Provide one unpadded D3 prompt within the model context.") }
    let count = tokens.dim(-1)
    let valid = all((tokens .>= 0) & (tokens .< config.vocabularySize))
    try checkedEval(valid)
    guard valid.item(Bool.self) else {
      throw ScoringError("state", "The D3 prompt contains a token outside the model vocabulary.")
    }
    var cache = try model.newCache(parameters: nil)
    let policy = FullAttention(causal: attention == .causal, step: prefill.resolvedStepSize())
    for index in cache.indices where !(cache[index] is MambaCache) {
      guard cache[index] is KVCacheSimple else {
        throw ScoringError("model", "Expected a plain full-attention cache for D3.")
      }
      cache[index] = policy
    }
    var state = LMOutput.State()
    state[mtpEmitFlagKey] = true
    let prepared = try model.prepare(
      input, cache: cache, state: state, prefill: .init(stepSize: count, chunking: .unchunked))
    if let failure = policy.failure { throw failure }
    guard case .logits(let output) = prepared,
      let hidden = output.state?[mtpLastHiddenStatesKey],
      hidden.shape == [1, count, config.hiddenSize]
    else { throw ScoringError("model", "Qwen3.5 did not return the complete D3 hidden state.") }
    try Task.checkCancellation()
    let readout = MLXArray(weights, [Self.rowCount, config.hiddenSize], dtype: dtype)
    let scores = matmul(hidden[0, -1].asType(dtype), readout.transposed()).asType(.float32)
    let probabilities = softmax(scores[..<optionCount] / temperature, axis: -1)
    try checkedEval(probabilities)
    try Task.checkCancellation()
    let result = probabilities.asArray(Float.self)
    guard result.allSatisfy(\.isFinite) else {
      throw ScoringError("model", "D3 returned nonfinite option probabilities.")
    }
    return result.map(Double.init)
  }

  // Project every row together. Split only queries, preserving the key domain of each row.
  private final class FullAttention: BaseKVCache, KVCacheAttentionProtocol {
    private static let sequenceAxis = 2
    private static let narrowHeadWidth = 32
    private static let minimumNarrowRows = 13
    private static let minimumRows = 2
    private(set) var failure: Error?
    let causal: Bool
    let step: Int

    init(causal: Bool, step: Int) {
      self.causal = causal
      self.step = max(1, step)
      super.init()
    }

    override func makeMask(
      n _: Int, windowSize _: Int?, returnArray _: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
      .none
    }

    func updateAndAttend(
      queries: MLXArray,
      keys: MLXArray,
      values: MLXArray,
      scale: Float,
      mask _: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
      // The cache protocol cannot throw. Stop evaluating layers after the first error
      // and report it as soon as the enclosing model call returns.
      if failure == nil {
        do {
          return try attend(queries, keys, values, scale)
        } catch {
          failure = error
          log.error("attention.failed error=\(error.localizedDescription, privacy: .private)")
        }
      }
      return MLXArray.zeros(queries.shape, dtype: queries.dtype)
    }

    private func attend(
      _ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray, _ scale: Float
    ) throws -> MLXArray {
      let count = queries.dim(Self.sequenceAxis)
      var parts: [MLXArray] = []
      // MLX uses a wide matrix-vector product for up to twelve FP32 rows.
      // For 32-wide heads, that switches the precision of the unfused attention
      // products. Evaluate at least thirteen rows together when possible.
      let narrow = queries.dtype == .float32 && queries.dim(-1) == Self.narrowHeadWidth
      let minimum = narrow ? Self.minimumNarrowRows : min(step, Self.minimumRows)
      let window = max(step, minimum)
      for start in stride(from: 0, to: count, by: window) {
        try Task.checkCancellation()
        let end = start + min(window, count - start)
        let lower = max(0, min(start, end - minimum))
        let visible = causal ? end : count
        let part = MLXFast.scaledDotProductAttention(
          queries: queries[.ellipsis, lower..<end, 0...],
          keys: keys[.ellipsis, ..<visible, 0...],
          values: values[.ellipsis, ..<visible, 0...],
          scale: scale,
          mask: causal ? .causal : .none)
        if step < count { try checkedEval(part) }
        parts.append(lower == start ? part : part[.ellipsis, (start - lower)..., 0...])
      }
      return parts.count == 1 ? parts[0] : concatenated(parts, axis: Self.sequenceAxis)
    }
  }
}
