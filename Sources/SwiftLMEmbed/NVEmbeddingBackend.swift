//
//  NVEmbeddingBackend.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Dispatch
import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import SwiftLMBackend
import SwiftLMCore
import SwiftLMMetrics
import SwiftLMTrace
import Tokenizers

private let log = AppLogger.logger(category: "NVEmbeddingBackend")

public enum NVEmbeddingRuntimeError: Error, Sendable, CustomStringConvertible {
  case modelNotLoaded
  case missingHiddenStates

  public var description: String {
    switch self {
    case .modelNotLoaded:
      return "NVIDIA embedding model is not loaded"
    case .missingHiddenStates:
      return "NVIDIA embedding model did not produce hidden states"
    }
  }
}

public enum NVEmbeddingPoolingMode: String, Equatable, Sendable {
  case meanTokens = "mean_tokens"
  case clsToken = "cls_token"
  case maxTokens = "max_tokens"
  case lastToken = "last_token"
}

public struct NVEmbeddingMetadata: Equatable, Sendable {
  public let modelType: String
  public let architecture: String
  public let embeddingDimension: Int
  public let maxSequenceLength: Int
  public let poolingMode: NVEmbeddingPoolingMode
  public let includePrompt: Bool
  public let padTokenID: Int
  public let paddingSide: NVEmbeddingPaddingSide

  static func load(
    modelID: String,
    modelDir: String,
    config: EmbeddingConfigFile? = nil
  ) throws -> NVEmbeddingMetadata {
    let configFile = try config ?? EmbeddingConfigFile.load(modelID: modelID, modelDir: modelDir)
    let pooling = try NVEmbeddingPoolingConfig.load(modelID: modelID, modelDir: modelDir)
    let sentenceConfig = try NVSentenceBertConfig.load(modelID: modelID, modelDir: modelDir)
    let tokenizerConfig = NVTokenizerConfig.load(modelDir: modelDir)
    return NVEmbeddingMetadata(
      modelType: configFile.modelType ?? "mistralbidirectional",
      architecture: configFile.architectures.first ?? "MistralBiDirectionalModel",
      embeddingDimension: pooling.wordEmbeddingDimension,
      maxSequenceLength: sentenceConfig.maxSequenceLength,
      poolingMode: pooling.mode,
      includePrompt: pooling.includePrompt,
      padTokenID: tokenizerConfig.padTokenID,
      paddingSide: tokenizerConfig.paddingSide
    )
  }
}

public enum NVEmbeddingPaddingSide: String, Codable, Equatable, Sendable {
  case left
  case right
}

public final class NVEmbeddingBackend: EmbeddingBackendProtocol, @unchecked Sendable {
  private static let nanosecondsPerSecond = 1_000_000_000.0

  private let descriptor: ModelDescriptor
  private let metadata: NVEmbeddingMetadata
  private let tuning: EmbeddingRuntimeTuning
  private var runtime: NVEmbeddingRuntime?

  public var modelID: String { descriptor.id }
  public var sizeBytes: Int64 { descriptor.sizeBytes }

  public init(
    descriptor: ModelDescriptor,
    metadata: NVEmbeddingMetadata,
    tuning: EmbeddingRuntimeTuning = .fallback
  ) {
    self.descriptor = descriptor
    self.metadata = metadata
    self.tuning = tuning
  }

  private var traceBackendObjectID: String {
    TraceContext.backendObjectID(of: self)
  }

  private func lifecycleContext() -> TraceContext {
    TraceContext(
      modelID: descriptor.id,
      modelKind: .embedding,
      loadID: TraceTaskLocal.loadID,
      backendObjectID: traceBackendObjectID
    )
  }

  private func requestContext() -> TraceContext {
    TraceContext(
      modelID: descriptor.id,
      modelKind: .embedding,
      loadID: TraceTaskLocal.loadID,
      backendObjectID: traceBackendObjectID,
      requestID: TraceTaskLocal.requestID
    )
  }

  public func launch() async throws {
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnBegin.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    let modelDirectory = URL(fileURLWithPath: descriptor.path)
    let data = try Data(contentsOf: modelDirectory.appendingPathComponent("config.json"))
    let configuration = try JSONDecoder().decode(
      NVMistralBiDirectionalConfiguration.self,
      from: data
    )
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnConfigParsed.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    let model = NVMistralBiDirectionalModel(configuration)
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnModelConstructed.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    try NVEmbeddingQuantization.validate(configuration.quantization)
    // loadWeights quantizes exactly the layers whose stored weights carry a
    // `scales` entry, so the checkpoint decides which layers are quantized and
    // the loader cannot disagree with it. An unquantized model passes nil here
    // and loads unchanged.
    try await loadWeights(
      modelDirectory: modelDirectory,
      model: model,
      quantization: configuration.quantization
    )
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnWeightsLoaded.rawValue,
      context: lifecycleContext(),
      snapshot: .current(),
      extras: quantizationExtras(configuration.quantization)
    )
    let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelDirectory)
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnTokenizerLoaded.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    runtime = NVEmbeddingRuntime(model: model, tokenizer: tokenizer)
    // Bound MLX's allocator cache so per-request intermediates do not
    // accumulate without limit. Data from BackendTrace `phase=tick`
    // showed `mlx_cache` growing from 4 KB to 40 GB in 80 s of indexing
    // traffic with `mlx_active` flat at the model weight; this cap holds
    // the cache near the steady-state working set instead.
    Memory.cacheLimit = NVEmbeddingBackend.cacheLimitBytes
    log.notice("nv_embedding.loaded model=\(self.descriptor.id, privacy: .public)")
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnRuntimeReady.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
  }

  /// Reports the precision the weights were loaded at, so a trace shows whether
  /// a run served quantized or full-precision weights. An unquantized model
  /// contributes no extras and its trace output is unchanged.
  private func quantizationExtras(
    _ quantization: BaseConfiguration.Quantization?
  ) -> [String: String] {
    guard let quantization else {
      return [:]
    }
    return [
      "quantization_bits": String(quantization.bits),
      "quantization_group_size": String(quantization.groupSize),
      "quantization_mode": quantization.mode.rawValue,
    ]
  }

  /// Hard cap on MLX's allocator cache. 2 GiB is large enough to retain
  /// the typical forward-pass intermediates across requests with similar
  /// shapes, and small enough to keep total footprint near the model
  /// weight plus working set.
  ///
  /// The value is calibrated against the BackendTrace data captured in
  /// the `Settle Duplicate-Load vs MLX-Cache` reproduction: without a
  /// cap, `mlx_cache` climbed from `4 KB` to `40 GB` over 80 seconds of
  /// indexing traffic; with the cap, it holds in a `2.09 GB - 2.18 GB`
  /// band. Silently lowering the value risks throughput; silently
  /// removing the call site reintroduces the leak.
  static var cacheLimitBytes: Int { configuredEmbeddingCacheLimitBytes() }

  /// Shrink the MLX allocator cache under a `hard` battery throttle, restoring
  /// the configured cap for `none`/`mild`. Mirrors `MLXEmbeddingBackend`.
  public func applyPowerThrottle(_ level: PowerThrottleLevel) {
    switch level {
    case .none, .mild:
      Memory.cacheLimit = NVEmbeddingBackend.cacheLimitBytes
    case .hard:
      Memory.cacheLimit = throttledEmbeddingCacheLimitBytes
    }
  }

  public func shutdown() {
    guard runtime != nil else {
      return
    }
    BackendTrace.notice(
      phase: TracePhase.Embedding.shutdownPre.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    runtime = nil
    BackendTrace.notice(
      phase: TracePhase.Embedding.shutdownRuntimeNil.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    Memory.clearCache()
    BackendTrace.notice(
      phase: TracePhase.Embedding.shutdownPostClearCache.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
  }

  public func countTokens(inputs: [String]) -> Int {
    guard let runtime else {
      return EmbeddingBackendTokenEstimator.countTokens(inputs: inputs)
    }
    return EmbeddingBackendTokenEstimator.countTokens(
      encodedInputs: encodeInputs(inputs, tokenizer: runtime.tokenizer)
    )
  }

  public func embed(inputs: [String]) throws -> EmbeddingForwardResult {
    guard let runtime else {
      throw NVEmbeddingRuntimeError.modelNotLoaded
    }
    let requestStarted = DispatchTime.now()
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPreTokenize.rawValue,
      context: requestContext(),
      snapshot: .current(),
      extras: ["input_count": "\(inputs.count)"]
    )
    let encoded = try encodeAndValidate(inputs, tokenizer: runtime.tokenizer)
    let forwardPlan = Self.makeForwardPlan(
      encoded: encoded,
      slotBudget: tuning.slotBudget,
      maxRows: tuning.maxRows
    )
    let aggregateStats = forwardPlan.stats
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPostTokenize.rawValue,
      context: requestContext(),
      snapshot: .current(),
      extras: [
        "batch_size": "\(aggregateStats.batchSize)",
        "max_seq_len": "\(aggregateStats.maxSeqLen)",
        "padding_ratio": String(format: "%.4f", aggregateStats.paddingRatio),
        "padded_slots": "\(aggregateStats.totalPaddedSlots)",
        "sub_batches": "\(aggregateStats.groupCount)",
        "total_tokens": "\(aggregateStats.totalTokens)",
      ]
    )
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPreForward.rawValue,
      context: requestContext(),
      snapshot: .current()
    )
    let result = try Self.executeForwardPlan(
      encoded: encoded,
      model: runtime.model,
      metadata: metadata,
      plan: forwardPlan
    )
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPostForward.rawValue,
      context: requestContext(),
      snapshot: .current()
    )
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPostPool.rawValue,
      context: requestContext(),
      snapshot: .current()
    )
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPostEval.rawValue,
      context: requestContext(),
      snapshot: .current()
    )
    recordForwardMetrics(result: result, requestStarted: requestStarted)
    return EmbeddingForwardResult(rows: result.rows, realTokens: result.stats.totalTokens)
  }

  /// Emit the per-request embedding metrics and the pre-return trace. Split out
  /// of `embed` to keep that method within the body-length limit.
  private func recordForwardMetrics(
    result: NVEmbeddingForwardResult,
    requestStarted: DispatchTime
  ) {
    let elapsedSeconds =
      Double(DispatchTime.now().uptimeNanoseconds - requestStarted.uptimeNanoseconds)
      / Self.nanosecondsPerSecond
    SwiftLMMetrics.observeValue("lmd_embed_padding_ratio", result.stats.paddingRatio)
    SwiftLMMetrics.observeValue(
      "lmd_embed_batch_tokens_real",
      Double(result.stats.totalTokens))
    SwiftLMMetrics.observeValue(
      "lmd_embed_batch_tokens_padded",
      Double(result.stats.totalPaddedSlots))
    if elapsedSeconds > 0 {
      SwiftLMMetrics.observeValue(
        "lmd_embed_tokens_per_second",
        Double(result.stats.totalTokens) / elapsedSeconds)
    }
    BackendTrace.debug(
      phase: TracePhase.Embedding.requestPreReturn.rawValue,
      context: requestContext(),
      snapshot: .current(),
      extras: ["row_count": "\(result.rows.count)"]
    )
  }

  /// Tokenize each input in full. Over-length inputs are not truncated here; the
  /// `embed` path rejects them so the caller sees an OpenAI-style error rather
  /// than a silently shortened embedding.
  func encodeInputs(_ inputs: [String], tokenizer: any MLXLMCommon.Tokenizer) -> [[Int]] {
    inputs.map { tokenizer.encode(text: $0, addSpecialTokens: true) }
  }

  /// Tokenize and reject any input longer than the model's context window, so
  /// the forward pass only ever runs on inputs that fit.
  func encodeAndValidate(
    _ inputs: [String], tokenizer: any MLXLMCommon.Tokenizer
  ) throws -> [[Int]] {
    let encoded = encodeInputs(inputs, tokenizer: tokenizer)
    if let offending = Self.firstOverLength(encoded, limit: metadata.maxSequenceLength) {
      throw EmbeddingInputTooLong(
        index: offending.index,
        tokenCount: offending.count,
        limit: metadata.maxSequenceLength
      )
    }
    return encoded
  }

  /// The first input whose token count exceeds `limit`, or nil when every input
  /// fits. Used to reject over-length requests before the forward pass.
  static func firstOverLength(_ encoded: [[Int]], limit: Int) -> (index: Int, count: Int)? {
    for (index, tokens) in encoded.enumerated() where tokens.count > limit {
      return (index, tokens.count)
    }
    return nil
  }

  func padEncoded(_ encodedGroup: [[Int]]) -> NVEmbeddingBatch {
    Self.padEncoded(encodedGroup, metadata: metadata)
  }

  func tokenize(inputs: [String], tokenizer: any MLXLMCommon.Tokenizer) -> NVEmbeddingBatch {
    let encoded = encodeInputs(inputs, tokenizer: tokenizer)
    return padEncoded(encoded)
  }

  static func forwardEncoded(
    encoded: [[Int]],
    model: NVMistralBiDirectionalModel,
    metadata: NVEmbeddingMetadata,
    slotBudget: Int,
    maxRows: Int
  ) throws -> [[Float]] {
    try forwardEncodedWithStats(
      encoded: encoded,
      model: model,
      metadata: metadata,
      slotBudget: slotBudget,
      maxRows: maxRows
    ).rows
  }

  static func forwardEncodedWithStats(
    encoded: [[Int]],
    model: NVMistralBiDirectionalModel,
    metadata: NVEmbeddingMetadata,
    slotBudget: Int,
    maxRows: Int
  ) throws -> NVEmbeddingForwardResult {
    let plan = makeForwardPlan(
      encoded: encoded,
      slotBudget: slotBudget,
      maxRows: maxRows
    )
    return try executeForwardPlan(
      encoded: encoded,
      model: model,
      metadata: metadata,
      plan: plan
    )
  }

  private static func makeForwardPlan(
    encoded: [[Int]],
    slotBudget: Int,
    maxRows: Int
  ) -> NVEmbeddingForwardPlan {
    let lengths = encoded.map(\.count)
    let groups = EmbeddingBatchPacker.pack(
      lengths: lengths,
      slotBudget: slotBudget,
      maxRows: maxRows
    )
    let stats = NVEmbeddingAggregateStats.from(encoded: encoded, groups: groups)
    return NVEmbeddingForwardPlan(groups: groups, stats: stats)
  }

  private static func executeForwardPlan(
    encoded: [[Int]],
    model: NVMistralBiDirectionalModel,
    metadata: NVEmbeddingMetadata,
    plan: NVEmbeddingForwardPlan
  ) throws -> NVEmbeddingForwardResult {
    var rows = Array(repeating: [Float](), count: encoded.count)

    for group in plan.groups {
      try Task.checkCancellation()
      let encodedGroup = group.map { encoded[$0] }
      let batch = padEncoded(encodedGroup, metadata: metadata)
      let hiddenStates = model(batch.inputIDs, attentionMask: batch.attentionMask)
      let pooled = poolHiddenStates(
        hiddenStates: hiddenStates,
        attentionMask: batch.attentionMask,
        metadata: metadata
      )
      pooled.eval()
      try Task.checkCancellation()

      // EmbeddingBatchPacker covers each original index exactly once, so this
      // loop assigns every result slot exactly once while preserving request order.
      for (rowOffset, originalIndex) in group.enumerated() {
        rows[originalIndex] = pooled[rowOffset].asArray(Float.self)
      }
    }

    return NVEmbeddingForwardResult(rows: rows, stats: plan.stats)
  }

  static func padEncoded(
    _ encodedGroup: [[Int]],
    metadata: NVEmbeddingMetadata
  ) -> NVEmbeddingBatch {
    var encodedInputs = encodedGroup
    if encodedInputs.isEmpty {
      encodedInputs = [[]]
    }
    let maxLength = encodedInputs.reduce(into: 1) { currentMax, tokens in
      currentMax = max(currentMax, tokens.count)
    }
    var tokenRows: [Int] = []
    var maskRows: [Int32] = []
    tokenRows.reserveCapacity(encodedInputs.count * maxLength)
    maskRows.reserveCapacity(encodedInputs.count * maxLength)
    for tokens in encodedInputs {
      let padCount = maxLength - tokens.count
      switch metadata.paddingSide {
      case .left:
        tokenRows.append(contentsOf: Array(repeating: metadata.padTokenID, count: padCount))
        tokenRows.append(contentsOf: tokens)
        maskRows.append(contentsOf: Array(repeating: 0, count: padCount))
        maskRows.append(contentsOf: Array(repeating: 1, count: tokens.count))
      case .right:
        tokenRows.append(contentsOf: tokens)
        tokenRows.append(contentsOf: Array(repeating: metadata.padTokenID, count: padCount))
        maskRows.append(contentsOf: Array(repeating: 1, count: tokens.count))
        maskRows.append(contentsOf: Array(repeating: 0, count: padCount))
      }
    }
    let batchSize = encodedInputs.count
    let totalTokens = encodedInputs.reduce(0) { $0 + $1.count }
    let totalSlots = batchSize * maxLength
    let paddingRatio = totalSlots > 0 ? Double(totalSlots - totalTokens) / Double(totalSlots) : 0.0
    let stats = NVEmbeddingBatchStats(
      batchSize: batchSize,
      maxSeqLen: maxLength,
      totalTokens: totalTokens,
      paddingRatio: paddingRatio
    )
    return NVEmbeddingBatch(
      inputIDs: MLXArray(tokenRows).reshaped(encodedInputs.count, maxLength),
      attentionMask: MLXArray(maskRows).reshaped(encodedInputs.count, maxLength),
      stats: stats
    )
  }

  static func poolHiddenStates(
    hiddenStates: MLXArray,
    attentionMask: MLXArray,
    metadata: NVEmbeddingMetadata
  ) -> MLXArray {
    // Mean-pool and L2-normalize in fp32: the division and normalization are the
    // most precision-sensitive steps, and the cast costs one elementwise pass.
    let hiddenStates32 = hiddenStates.asType(.float32)
    let mask = attentionMask.asType(.float32)
    let expandedMask = mask.expandedDimensions(axes: [-1])
    let summed = sum(hiddenStates32 * expandedMask, axis: 1)
    let counts = MLX.maximum(
      sum(mask, axis: -1, keepDims: true),
      MLXArray(Float(1.0)).asType(.float32)
    )
    var pooled = summed / counts
    if metadata.embeddingDimension < pooled.dim(-1) {
      pooled = pooled[0..., 0..<metadata.embeddingDimension]
    }
    return pooled.l2Normalized()
  }
}

// MARK: - Forward Planning

struct NVEmbeddingForwardResult: Sendable {
  let rows: [[Float]]
  let stats: NVEmbeddingAggregateStats
}

struct NVEmbeddingForwardPlan: Sendable {
  let groups: [[Int]]
  let stats: NVEmbeddingAggregateStats
}

struct NVEmbeddingAggregateStats: Sendable {
  let batchSize: Int
  let maxSeqLen: Int
  let totalTokens: Int
  let totalPaddedSlots: Int
  let groupCount: Int

  var paddingRatio: Double {
    guard totalPaddedSlots > 0 else {
      return 0.0
    }
    return 1.0 - Double(totalTokens) / Double(totalPaddedSlots)
  }

  static func from(encoded: [[Int]], groups: [[Int]]) -> NVEmbeddingAggregateStats {
    var maxSeqLen = 0
    var totalTokens = 0
    var totalPaddedSlots = 0

    for group in groups {
      var groupMaxSeqLen = 1
      for index in group {
        let tokenCount = encoded[index].count
        totalTokens += tokenCount
        groupMaxSeqLen = max(groupMaxSeqLen, tokenCount)
      }
      maxSeqLen = max(maxSeqLen, groupMaxSeqLen)
      totalPaddedSlots += group.count * groupMaxSeqLen
    }

    return NVEmbeddingAggregateStats(
      batchSize: encoded.count,
      maxSeqLen: maxSeqLen,
      totalTokens: totalTokens,
      totalPaddedSlots: totalPaddedSlots,
      groupCount: groups.count
    )
  }
}

// MARK: - Batch Tensors

struct NVEmbeddingBatch {
  let inputIDs: MLXArray
  let attentionMask: MLXArray
  let stats: NVEmbeddingBatchStats
}

struct NVEmbeddingBatchStats: Sendable {
  let batchSize: Int
  let maxSeqLen: Int
  let totalTokens: Int
  let paddingRatio: Double
}

private struct NVEmbeddingRuntime {
  let model: NVMistralBiDirectionalModel
  let tokenizer: any MLXLMCommon.Tokenizer
}

struct NVEmbeddingPoolingConfig: Decodable, Equatable, Sendable {
  let wordEmbeddingDimension: Int
  let poolingModeCLSToken: Bool
  let poolingModeMeanTokens: Bool
  let poolingModeMaxTokens: Bool
  let poolingModeLastToken: Bool
  let includePrompt: Bool

  var mode: NVEmbeddingPoolingMode {
    if poolingModeCLSToken {
      return .clsToken
    }
    if poolingModeMeanTokens {
      return .meanTokens
    }
    if poolingModeMaxTokens {
      return .maxTokens
    }
    if poolingModeLastToken {
      return .lastToken
    }
    return .meanTokens
  }

  enum CodingKeys: String, CodingKey {
    case wordEmbeddingDimension = "word_embedding_dimension"
    case poolingModeCLSToken = "pooling_mode_cls_token"
    case poolingModeMeanTokens = "pooling_mode_mean_tokens"
    case poolingModeMaxTokens = "pooling_mode_max_tokens"
    case poolingModeLastToken = "pooling_mode_lasttoken"
    case includePrompt = "include_prompt"
  }

  init(from decoder: Swift.Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    wordEmbeddingDimension = try container.decode(Int.self, forKey: .wordEmbeddingDimension)
    poolingModeCLSToken =
      try container.decodeIfPresent(Bool.self, forKey: .poolingModeCLSToken) ?? false
    poolingModeMeanTokens =
      try container.decodeIfPresent(Bool.self, forKey: .poolingModeMeanTokens) ?? false
    poolingModeMaxTokens =
      try container.decodeIfPresent(Bool.self, forKey: .poolingModeMaxTokens) ?? false
    poolingModeLastToken =
      try container.decodeIfPresent(Bool.self, forKey: .poolingModeLastToken) ?? false
    includePrompt = try container.decodeIfPresent(Bool.self, forKey: .includePrompt) ?? true
  }

  static func load(modelID: String, modelDir: String) throws -> NVEmbeddingPoolingConfig {
    let path = "\(modelDir)/1_Pooling/config.json"
    do {
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      return try JSONDecoder().decode(NVEmbeddingPoolingConfig.self, from: data)
    } catch {
      throw EmbeddingBackendSelectionError.invalidConfig(modelID: modelID, path: path)
    }
  }
}

struct NVSentenceBertConfig: Decodable, Equatable, Sendable {
  let maxSequenceLength: Int

  enum CodingKeys: String, CodingKey {
    case maxSequenceLength = "max_seq_length"
  }

  static func load(modelID: String, modelDir: String) throws -> NVSentenceBertConfig {
    let path = "\(modelDir)/sentence_bert_config.json"
    do {
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      return try JSONDecoder().decode(NVSentenceBertConfig.self, from: data)
    } catch {
      throw EmbeddingBackendSelectionError.invalidConfig(modelID: modelID, path: path)
    }
  }
}

struct NVTokenizerConfig: Decodable, Equatable, Sendable {
  let padToken: String?
  let paddingSide: NVEmbeddingPaddingSide

  var padTokenID: Int {
    if padToken == "<unk>" {
      return 0
    }
    if padToken == "<s>" {
      return 1
    }
    return 2
  }

  enum CodingKeys: String, CodingKey {
    case padToken = "pad_token"
    case paddingSide = "padding_side"
  }

  static func load(modelDir: String) -> NVTokenizerConfig {
    let path = "\(modelDir)/tokenizer_config.json"
    guard
      let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
      let config = try? JSONDecoder().decode(NVTokenizerConfig.self, from: data)
    else {
      return NVTokenizerConfig(padToken: "</s>", paddingSide: .right)
    }
    return config
  }
}
