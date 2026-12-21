//
//  ChatMemoryEstimate+DecisionHeads.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "DecisionHeadMemory")

extension ChatMemoryEstimate {
  public enum DecisionHead: Sendable {
    case clef(configuration: Data, weightBytes: Int64)
    case openJev
  }

  // A Hugging Face snapshot uses the repository name, excluding the organization.
  public static func hasOpenJevName(_ directory: URL) -> Bool {
    let parent = directory.deletingLastPathComponent()
    let repository = parent.deletingLastPathComponent().lastPathComponent
    let prefix = "models--"
    if parent.lastPathComponent == "snapshots", repository.hasPrefix(prefix) {
      let name = String(repository.dropFirst(prefix.count))
      if let separator = name.range(of: "--") {
        return name[separator.upperBound...].lowercased().contains("openjev")
      }
      if !name.isEmpty { return name.lowercased().contains("openjev") }
    }
    return directory.lastPathComponent.lowercased().contains("openjev")
  }

  private struct HeadMetadata: Decodable {
    let modelType: String
    let architectures: [String]?
    let maxPositionEmbeddings: Int?
  }

  private static func readDecisionHead(
    _ head: DecisionHead, metadata: Data, modelBytes: Int64
  ) throws -> (root: HeadMetadata, joint: JointHead?)? {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let root = try decoder.decode(HeadMetadata.self, from: metadata)
    switch head {
    case .openJev:
      guard root.modelType == "qwen3_5" else { return nil }
      guard root.architectures != ["Qwen3_5Model"] else {
        throw EstimationError.invalid("OpenJev requires a Qwen3.5 model with vocabulary logits.")
      }
      return (root, nil)
    case let .clef(configuration, weightBytes):
      let config = try decoder.decode(JointHead.self, from: configuration)
      try config.validate(weightBytes: weightBytes, modelBytes: modelBytes)
      return (root, config)
    }
  }

  public static func estimateDecisionHead(
    metadata: Data,
    head: DecisionHead,
    modelBytes: Int64,
    contextLength: Int?,
    options: ChatLoadOptions?
  ) throws -> ChatMemoryEstimate? {
    guard let (root, joint) = try readDecisionHead(head, metadata: metadata, modelBytes: modelBytes)
    else { return nil }
    try validateHeadOptions(options)
    var target = try Model.read(metadata)
    guard target.isQwen35, let intermediate = target.intermediateSize, intermediate > 0,
      joint == nil || joint?.hiddenSize == target.hiddenSize
    else { throw EstimationError.invalid("Check the decision head and Qwen3.5 dimensions.") }

    // OpenJev limits all prompts combined. Clef fits all fields in a single prompt.
    let openJevLimit = 1_048_576
    let clefLimit = 16_384
    let ceiling = joint == nil ? openJevLimit : clefLimit
    let maximum = target.maxPositionEmbeddings ?? root.maxPositionEmbeddings ?? ceiling
    let length = min(contextLength ?? maximum, maximum, ceiling)
    guard length > 0, modelBytes > 0 else {
      throw EstimationError.invalid("Use positive decision model and context sizes.")
    }
    let unknown = target.unknownPrecision
    if unknown { target.dtype = "float32" }
    let bytes = try target.elementBytes()
    let layout = try target.cacheLayout(bytes: bytes)
    let workspace = try DecisionWorkspace(target: target, bytes: bytes, intermediate: intermediate)
    let tokens = Int64(length)
    let rows = min(tokens, Int64(options?.prefillSize ?? Limits.defaultPrefill))
    let costs = try workspace.headCosts(tokens: tokens, rows: rows, layout: layout, joint: joint)
    // OpenJev uses one screenshot. Clef can fill the prompt with multiple images.
    let prefill = try decisionPrefill(
      metadata: metadata,
      tokens: options?.languageOnly == true ? 0 : tokens,
      bytes: bytes,
      text: costs.prefill,
      singleImage: joint == nil)
    let total = try sum(modelBytes, costs.cache, prefill)
    log.debug("decision.head_estimated bytes=\(total, privacy: .public)")
    return ChatMemoryEstimate(
      modelBytes: modelBytes,
      allocatorPaddingBytes: nil,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: costs.cache,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: prefill,
      decodeBytes: 0,
      totalBytes: total,
      parallel: 1,
      contextLength: length,
      kvBits: Int(bytes * Limits.bitsPerByte),
      isLowerBound: unknown)
  }

  private static func validateHeadOptions(_ options: ChatLoadOptions?) throws {
    guard let options else { return }
    guard (options.parallel ?? 1) > 0, (options.prefillSize ?? 1) > 0 else {
      throw EstimationError.invalid("Use positive parallel and prefill sizes.")
    }
    guard options.speculation == nil, options.draftModel == nil, options.adapter == nil,
      !options.turboKV, !options.streamExperts,
      options.kvBits == nil, options.recurrentSnapshot != .int8,
      options.stateFormat != .bf16, options.kvFormat == nil, options.activeKVDiskMB == nil,
      options.prefillBackend == nil || options.prefillBackend == .mlx
    else {
      throw EstimationError.invalid("Use decision models without generation options or adapters.")
    }
  }
}

// MARK: - Qwen3.5 scoring

extension ChatMemoryEstimate {
  // The head uses BF16 parameters. Reserve Float32 intermediates for mixed precision.
  struct JointHead: Decodable {
    let hiddenSize: Int64
    let width: Int64
    let heads: Int64
    let feedforward: Int64
    let routingLayers: Int64
    let layers: Int64

    func validate(weightBytes: Int64, modelBytes: Int64) throws {
      guard hiddenSize > 0, width > 0, heads > 0, width.isMultiple(of: heads),
        feedforward > 0, routingLayers >= 0, layers >= 0,
        weightBytes > 0, weightBytes < modelBytes
      else { throw EstimationError.invalid("Check Clef dimensions and joint head file size.") }
      guard try parameterBytes() <= weightBytes else {
        throw EstimationError.invalid("The Clef joint head is too small for its declared layers.")
      }
    }

    // Count the six input projections, norms, type embeddings, residual scorer and scales.
    // Each evidence layer has one packed attention module. Each decoder layer has two.
    func parameterBytes() throws -> Int64 {
      let projections: Int64 = 6
      let matrices: Int64 = 4
      let vectors: Int64 = 11
      let scalars: Int64 = 4
      let square = try product(matrices, width, width)
      let base = try sum(
        product(Limits.pair, hiddenSize),
        product(projections, hiddenSize, width),
        product(vectors, width),
        square,
        scalars)
      let block = try sum(
        square, product(Limits.pair, width, feedforward), product(vectors, width), feedforward)
      let decoder = try sum(block, square, product(matrices, width))
      return try product(
        Limits.halfBytes, sum(base, product(routingLayers, block), product(layers, decoder)))
    }

    // Every question and every option has a nonempty token span. The tokenizer determines
    // how many options fit, so reserve all spans permitted by both the schema and context.
    func peak(tokens: Int64) throws -> Int64 {
      let questionLimit: Int64 = 64
      let optionLimit: Int64 = 255
      let fields = min(questionLimit, tokens)
      let options = min(tokens, try product(fields, optionLimit))
      let states = try product(tokens, hiddenSize, Limits.floatBytes)
      let queries = try product(options, width, Limits.floatBytes)
      let memory = try product(tokens, width, Limits.floatBytes)
      // The joined hidden states, normalized rows and gathered output embeddings overlap.
      let retained = try sum(states, states, states, memory, queries)
      let evidence = try layerWork(count: options, tokens: tokens, memory: memory)
      let decoder = try layerWork(count: fields, tokens: tokens, memory: memory)
      let featureWidth: Int64 = 4
      let features = try product(featureWidth, min(options, optionLimit), width, Limits.floatBytes)
      // Clef evaluates each routing and decoder layer before starting its successor.
      let work = max(routingLayers > 0 ? evidence : 0, layers > 0 ? decoder : 0, features)
      return try sum(retained, work)
    }

    private func layerWork(count: Int64, tokens: Int64, memory: Int64) throws -> Int64 {
      let scores = try product(Limits.pair, heads, count, tokens, Limits.floatBytes)
      let rows = try product(count, width, Limits.floatBytes)
      let mlp = try product(Limits.pair, count, feedforward, Limits.floatBytes)
      // Memory normalization, keys and values coexist with queries and attention outputs.
      return try sum(memory, memory, memory, rows, rows, scores, mlp)
    }
  }
}

// MARK: - DecisionWorkspace

extension ChatMemoryEstimate.DecisionWorkspace {
  func headCosts(
    tokens: Int64,
    rows: Int64,
    layout: ChatMemoryEstimate.Layout,
    joint: ChatMemoryEstimate.JointHead?
  ) throws -> (cache: Int64, prefill: Int64) {
    typealias Estimate = ChatMemoryEstimate
    typealias Limits = Estimate.Limits
    // An uneven cache extension can leave up to 255 unused rows after the prompt.
    let capacity = try Estimate.sum(tokens, Limits.cacheStep - 1)
    let tensor = try Estimate.product(capacity, keys)
    let padded = try Estimate.sum(
      tensor, Estimate.allocatorPadding([tensor], pageSize: Int64(getpagesize())))
    let history = try Estimate.product(layout.attention, Limits.pair, padded)
    let cache = try Estimate.sum(layout.fixed, history)
    let chunk = try peak(tokens: rows, window: rows, layout: layout)
    // Queries in this chunk can see the complete preceding history in each full layer.
    let past = try Estimate.product(layout.attention, rows, tokens - rows, scorePair)
    let backbone = try Estimate.sum(chunk, past, history)
    if let joint {
      let captured = try Estimate.product(tokens, hidden)
      let scoring = try joint.peak(tokens: tokens)
      let work = try Estimate.sum(captured, max(backbone, scoring))
      // The catalog already includes the stored head. Its BF16 copy can overlap those bytes.
      let parameters = try joint.parameterBytes()
      return (cache, try Estimate.sum(parameters, max(parameters, work)))
    }
    // OpenJev retains the common-prefix cache while it scores a copy for one continuation.
    let logits = try Estimate.product(rows, model.vocabSize, model.elementBytes())
    let normalized = try Estimate.product(Limits.pair, model.vocabSize, Limits.floatBytes)
    let prefill = try Estimate.sum(backbone, logits, normalized)
    return (try Estimate.product(Limits.pair, cache), prefill)
  }
}
