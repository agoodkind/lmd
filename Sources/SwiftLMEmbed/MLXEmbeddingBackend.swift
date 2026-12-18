//
//  MLXEmbeddingBackend.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXEmbedders
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import SwiftLMBackend
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMTrace
import Tokenizers

public enum MLXEmbeddingRuntimeError: Error {
  case invalidEmbeddingGemma2Tokens
  case invalidLFM2Configuration
  case modelNotLoaded
}

/// Loads weights from ``ModelDescriptor/path`` via MLXEmbedders and runs batched pooling.
public final class MLXEmbeddingBackend: EmbeddingBackendProtocol, @unchecked Sendable {
  private let descriptor: ModelDescriptor
  private let admittedContextLength: Int?
  private var container: MLXEmbedders.EmbedderModelContainer?
  private var retrieval: LFM2Input?
  private var multimedia: (any CountedMultimodalEmbedding)?
  private var colQwen: ColQwen25Retriever?

  public var modelID: String { descriptor.id }
  public var sizeBytes: Int64 { descriptor.sizeBytes }

  public init(descriptor: ModelDescriptor, admittedContextLength: Int? = nil) {
    self.descriptor = descriptor
    self.admittedContextLength = admittedContextLength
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
    let resolved = ResolvedModelConfiguration(
      directory: URL(fileURLWithPath: descriptor.path))
    let settings = try EmbeddingConfigFile.load(modelID: modelID, modelDir: descriptor.path)
    if settings.modelType == "colqwen2_5" {
      guard let admittedContextLength, admittedContextLength > 0 else {
        throw EmbeddingMediaError.admissionMissing
      }
      Memory.cacheLimit = MLXEmbeddingBackend.cacheLimitBytes
      colQwen = try await ColQwen25EmbeddingFactory.shared._load(
        configuration: resolved, tokenizerLoader: #huggingFaceTokenizerLoader())
    } else if settings.supportsMedia {
      // One model serves text and media. Each encoder loads on first use.
      let loaded = try await MultimodalEmbeddingFactory.shared._load(
        configuration: resolved, tokenizerLoader: #huggingFaceTokenizerLoader())
      guard let counted = loaded as? any CountedMultimodalEmbedding else {
        throw EmbeddingMediaError.unsupported
      }
      multimedia = counted
    } else {
      let context = try await EmbedderModelFactory.shared._load(
        configuration: resolved,
        tokenizerLoader: #huggingFaceTokenizerLoader()
      )
      if let model = context.model as? LFM2BidirectionalModel {
        let directory = URL(fileURLWithPath: descriptor.path)
        retrieval = try LFM2Input(
          metadata: Data(contentsOf: directory.appendingPathComponent("config.json")),
          tokenizer: Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")),
          config: model.configuration)
      }
      container = EmbedderModelFactory.shared._wrap(context)
    }
    // Bound MLX's allocator cache; see NVEmbeddingBackend for the
    // rationale and the trace data this is calibrated against.
    Memory.cacheLimit = MLXEmbeddingBackend.cacheLimitBytes
    BackendTrace.notice(
      phase: TracePhase.Embedding.spawnRuntimeReady.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
  }

  /// Mirrors `NVEmbeddingBackend.cacheLimitBytes`. See the rationale on
  /// that constant for why this value is the contract.
  static var cacheLimitBytes: Int { configuredEmbeddingCacheLimitBytes() }

  /// Shrink the MLX allocator cache under a `hard` battery throttle, restoring
  /// the configured cap for `none`/`mild`. Applied between requests by the
  /// router; with concurrency throttled there is a clean moment to change it.
  public func applyPowerThrottle(_ level: PowerThrottleLevel) {
    switch level {
    case .none, .mild:
      Memory.cacheLimit = MLXEmbeddingBackend.cacheLimitBytes
    case .hard:
      Memory.cacheLimit =
        colQwen == nil
        ? throttledEmbeddingCacheLimitBytes
        : min(throttledEmbeddingCacheLimitBytes, MLXEmbeddingBackend.cacheLimitBytes)
    }
  }

  public func shutdown() {
    guard container != nil || multimedia != nil || colQwen != nil else {
      return
    }
    BackendTrace.notice(
      phase: TracePhase.Embedding.shutdownPre.rawValue,
      context: lifecycleContext(),
      snapshot: .current()
    )
    container = nil
    multimedia = nil
    colQwen = nil
    retrieval = nil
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

  public func embed(items: [OpenAIEmbeddingRequest.Item]) async throws -> EmbeddingForwardResult {
    if let colQwen, let admittedContextLength {
      return try await ColQwenMedia.forward(
        items, model: colQwen, maximumInputTokens: admittedContextLength)
    }
    guard let multimedia else { throw EmbeddingMediaError.unsupported }
    return try await EmbeddingMedia.forward(items, model: multimedia)
  }

  public func rerank(_ request: OpenAIRerankRequest) async throws -> OpenAIRerankRequest.Response {
    guard let colQwen, let admittedContextLength else { throw EmbeddingMediaError.unsupported }
    return try await ColQwenRerank.response(
      request, model: colQwen, maximumInputTokens: admittedContextLength)
  }

  public func embed(inputs: [String]) async throws -> EmbeddingForwardResult {
    if let colQwen, let admittedContextLength {
      return try await ColQwenMedia.text(
        inputs, model: colQwen, maximumInputTokens: admittedContextLength)
    }
    if let multimedia {
      return try await EmbeddingMedia.text(inputs, model: multimedia)
    }
    guard let container else {
      throw MLXEmbeddingRuntimeError.modelNotLoaded
    }
    let traceCtx = requestContext()
    Self.traceEmbed(
      TracePhase.Embedding.requestPreTokenize.rawValue,
      context: traceCtx,
      extras: ["input_count": "\(inputs.count)"]
    )
    return try await container.perform { [retrieval] context in
      let encoded: [[Int]]
      if let retrieval {
        encoded = try retrieval.encode(inputs) { text in
          context.tokenizer.encode(text: text, addSpecialTokens: false)
        }
      } else if let gemma = context.model as? EmbeddingGemma2 {
        let tokenizer = context.tokenizer
        encoded = try Self.gemmaTokens(
          inputs,
          begin: tokenizer.bosToken.flatMap { token in tokenizer.convertTokenToId(token) },
          end: tokenizer.eosTokenId ?? tokenizer.convertTokenToId("<eos>"),
          vocabulary: gemma.vocabularySize
        ) { text in
          tokenizer.encode(text: text, addSpecialTokens: false)
        }
      } else {
        encoded = try Self.encodeAndValidate(inputs, context: context)
      }
      return try Self.embeddings(
        encoded,
        model: context.model,
        pooling: context.pooling,
        padding: context.model is EmbeddingGemma2 ? 0 : (context.tokenizer.eosTokenId ?? 0),
        trace: traceCtx)
    }
  }

  // Match EmbeddingGemma2Sequence for text. The endpoint accepts caller-supplied task
  // prompts and rejects excess tokens before the model would truncate the sequence.
  static func gemmaTokens(
    _ inputs: [String],
    begin: Int?,
    end: Int?,
    vocabulary: Int,
    tokenize: (String) -> [Int]
  ) throws -> [[Int]] {
    let limit = EmbeddingGemma2Configuration.contextLength
    guard let begin, let end, begin != end else {
      throw MLXEmbeddingRuntimeError.invalidEmbeddingGemma2Tokens
    }
    return try inputs.enumerated().map { index, text in
      let ids = [begin] + tokenize(text) + [end]
      guard ids.count <= limit else {
        throw EmbeddingInputTooLong(index: index, tokenCount: ids.count, limit: limit)
      }
      guard ids.allSatisfy({ (0..<vocabulary).contains($0) }) else {
        throw MLXEmbeddingRuntimeError.invalidEmbeddingGemma2Tokens
      }
      return ids
    }
  }

  static func embeddings(
    _ encoded: [[Int]],
    model: any EmbeddingModel,
    pooling: Pooling,
    padding: Int,
    trace traceCtx: TraceContext
  ) throws -> EmbeddingForwardResult {
    let batches = Self.batches(for: encoded, model: model)
    let maxLength = encoded.reduce(into: 1) { acc, elem in
      acc = max(acc, elem.count)
    }
    let batchSize = encoded.count
    let totalTokens = encoded.reduce(0) { $0 + $1.count }
    let totalSlots = batches.reduce(0) { total, indices in
      let width = indices.map { encoded[$0].count }.max() ?? 0
      return total + indices.count * width
    }
    let paddingRatio =
      totalSlots > 0 ? Double(totalSlots - totalTokens) / Double(totalSlots) : 0.0
    Self.traceEmbed(
      TracePhase.Embedding.requestPostTokenize.rawValue,
      context: traceCtx,
      extras: [
        "batch_size": "\(batchSize)",
        "max_seq_len": "\(maxLength)",
        "total_tokens": "\(totalTokens)",
        "padding_ratio": String(format: "%.4f", paddingRatio),
      ]
    )
    // Record the real token count so both embedding backends emit the metric
    // the /v1/embeddings usage field is documented against.
    SwiftLMMetrics.observeValue("lmd_embed_batch_tokens_real", Double(totalTokens))
    var rows = Array(repeating: [Float](), count: encoded.count)
    for indices in batches {
      try Task.checkCancellation()
      let lengths = indices.map { encoded[$0].count }
      let width = lengths.max() ?? 0
      let padded = stacked(
        indices.map { index in
          let row = encoded[index]
          return MLXArray(row + Array(repeating: padding, count: width - row.count))
        })
      let result = pooledEmbeddings(
        padded,
        lengths: lengths,
        model: model,
        pooling: pooling,
        trace: traceCtx)
      traceEmbed(TracePhase.Embedding.requestPostPool.rawValue, context: traceCtx)
      result.eval()
      traceEmbed(TracePhase.Embedding.requestPostEval.rawValue, context: traceCtx)
      for (index, row) in zip(indices, extractRows(result)) { rows[index] = row }
    }
    Self.traceEmbed(
      TracePhase.Embedding.requestPreReturn.rawValue,
      context: traceCtx,
      extras: ["row_count": "\(rows.count)"]
    )
    return EmbeddingForwardResult(rows: rows, realTokens: totalTokens)
  }

  private static func batches(for encoded: [[Int]], model: any EmbeddingModel) -> [[Int]] {
    if model is EmbeddingGemma2 {
      // Match the upstream text batch budget. A longer sequence runs on its own.
      let slots = 1_024
      return EmbeddingBatchPacker.pack(
        lengths: encoded.map(\.count), slotBudget: slots, maxRows: slots)
    }
    // LFM2 masks attention keys but its centered convolution reads padding. Group only
    // equal lengths to give each input the boundaries it has when encoded alone.
    if model is LFM2BidirectionalModel {
      return Array(Dictionary(grouping: encoded.indices) { encoded[$0].count }.values)
    }
    return encoded.isEmpty ? [] : [Array(encoded.indices)]
  }

  static func pooledEmbeddings(
    _ padded: MLXArray,
    lengths: [Int],
    model: any EmbeddingModel,
    pooling: Pooling,
    trace: TraceContext
  ) -> MLXArray {
    if let encoder = model as? LFM2BidirectionalModel {
      traceEmbed(TracePhase.Embedding.requestPreForward.rawValue, context: trace)
      let output = encoder(padded)
      traceEmbed(TracePhase.Embedding.requestPostForward.rawValue, context: trace)
      return Pooling(strategy: .cls)(output).asType(.float32).l2Normalized()
    }
    // A real end token can have the same ID as padding.
    let positions = MLXArray(0..<padded.dim(1))
    let mask = positions .< MLXArray(lengths).expandedDimensions(axis: 1)
    let tokenTypes = MLXArray.zeros(like: padded)
    traceEmbed(TracePhase.Embedding.requestPreForward.rawValue, context: trace)
    let output = model(
      padded, positionIds: nil, tokenTypeIds: tokenTypes, attentionMask: mask)
    traceEmbed(TracePhase.Embedding.requestPostForward.rawValue, context: trace)
    // EmbeddingGemma2 already masks, pools, projects and normalizes its output.
    if model is EmbeddingGemma2 { return pooling(output, mask: mask) }
    if model is Qwen2CodeEmbedding {
      return Pooling(strategy: .last)(output, mask: mask).asType(.float32).l2Normalized()
    }
    return pooling(output, mask: mask, normalize: true, applyLayerNorm: true)
  }

  /// Emit one embedding trace phase. Split out so `embed` stays within the
  /// body-length limit; static so the `perform` closure need not capture `self`.
  private static func traceEmbed(
    _ phase: String,
    context: TraceContext,
    extras: [String: String] = [:]
  ) {
    BackendTrace.debug(phase: phase, context: context, snapshot: .current(), extras: extras)
  }
}

// MARK: - MLXEmbeddingBackend

extension MLXEmbeddingBackend {
  /// Reject over-length input before the model truncates it and returns an incorrect token count.
  private static func encodeAndValidate(
    _ inputs: [String], context: EmbedderModelContext
  ) throws -> [[Int]] {
    let encoded = inputs.map { context.tokenizer.encode(text: $0, addSpecialTokens: true) }
    if let model = context.model as? Qwen2CodeEmbedding {
      for tokens in encoded {
        guard !tokens.isEmpty, tokens.allSatisfy({ (0..<model.vocabularySize).contains($0) })
        else { throw EmbeddingMediaError.invalidItem }
      }
    }
    if let limit = context.model.maxPositionEmbeddings,
      let offending = firstOverLength(encoded, limit: limit)
    {
      throw EmbeddingInputTooLong(
        index: offending.index, tokenCount: offending.count, limit: limit)
    }
    return encoded
  }

  /// The first input whose token count exceeds `limit`, or nil when every input
  /// fits.
  private static func firstOverLength(
    _ encoded: [[Int]], limit: Int
  ) -> (index: Int, count: Int)? {
    for (index, tokens) in encoded.enumerated() where tokens.count > limit {
      return (index, tokens.count)
    }
    return nil
  }

  /// Copy the pooled rows in batch order.
  private static func extractRows(_ result: MLXArray) -> [[Float]] {
    let batchCount = result.shape[0]
    var rows: [[Float]] = []
    rows.reserveCapacity(batchCount)
    for i in 0..<batchCount {
      rows.append(result[i].asArray(Float.self))
    }
    return rows
  }
}

// MARK: - LFM2Input

struct LFM2Input: Sendable {
  private let start: Int
  private let limit: Int

  init(metadata: Data, tokenizer: Data, config: LFM2BidirectionalConfiguration) throws {
    struct Model: Decodable {
      let bosTokenId: Int
    }
    struct TokenizerSettings: Decodable {
      let maxLength: Int
      let addBosToken: Bool
      let addEosToken: Bool
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let settings = try decoder.decode(TokenizerSettings.self, from: tokenizer)
    start = try decoder.decode(Model.self, from: metadata).bosTokenId
    limit = min(settings.maxLength, config.maxPositionEmbeddings ?? settings.maxLength)
    guard config.mlx.head == .embedding, config.mlx.pooling == "cls",
      settings.addBosToken, !settings.addEosToken, limit > 0, (0..<config.vocabSize).contains(start)
    else { throw MLXEmbeddingRuntimeError.invalidLFM2Configuration }
  }

  // The endpoint accepts raw text. Callers supply the checkpoint's query or document prefix.
  func encode(_ inputs: [String], tokenize: (String) -> [Int]) throws -> [[Int]] {
    try inputs.enumerated().map { index, text in
      let ids = [start] + tokenize(text)
      guard ids.count <= limit else {
        throw EmbeddingInputTooLong(index: index, tokenCount: ids.count, limit: limit)
      }
      return ids
    }
  }
}
