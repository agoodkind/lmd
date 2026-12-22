//
//  GuidedChat.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import LMDModels
import MLX
import MLXGuidedGeneration
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "ResponseFormat")

// MARK: - ResponseFormat

struct ResponseFormat: Decodable {
  struct Schema: Decodable {
    let name: String
    let schema: [String: JSONValue]

    enum CodingKeys: CodingKey {
      case name, schema, strict
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      name = try fields.decode(String.self, forKey: .name)
      schema = try fields.decode([String: JSONValue].self, forKey: .schema)
      _ = try fields.decodeIfPresent(Bool.self, forKey: .strict)
    }
  }

  let type: String
  let jsonSchema: Schema?

  enum CodingKeys: String, CodingKey {
    case type
    case jsonSchema = "json_schema"
  }

  static func invalid(_ message: String) -> DecodingError {
    .dataCorrupted(
      .init(
        codingPath: [ChatCompletionRequest.CodingKeys.responseFormat],
        debugDescription: message))
  }

  func grammarSchema() throws -> String? {
    switch type {
    case "text":
      guard jsonSchema == nil else { throw Self.invalid("Use type json_schema with json_schema.") }
      return nil
    case "json_object":
      guard jsonSchema == nil else { throw Self.invalid("Use type json_schema with json_schema.") }
      return #"{"type":"object","additionalProperties":true}"#
    case "json_schema":
      guard let jsonSchema, !jsonSchema.name.isEmpty else {
        throw Self.invalid("Provide json_schema.name and json_schema.schema.")
      }
      try Self.validate(.object(jsonSchema.schema))
      let data = try JSONEncoder().encode(jsonSchema.schema)
      guard let schema = String(data: data, encoding: .utf8) else {
        throw Self.invalid("Encode the JSON Schema as UTF-8.")
      }
      return schema
    default:
      throw Self.invalid("Choose text, json_object or json_schema for response_format.type.")
    }
  }

  // XGrammar warns and ignores some JSON Schema keywords. Reject unknown constraints
  // before compiling a grammar that would accept more than the client requested.
  static func validate(_ schema: JSONValue) throws {
    guard case .object(let fields) = schema, !fields.isEmpty else {
      throw invalid("Provide a nonempty schema object.")
    }
    for (key, value) in fields {
      switch key {
      case "title", "description", "type", "enum", "const", "required",
        "minLength", "maxLength", "minItems", "maxItems":
        continue
      case "properties", "$defs", "definitions":
        guard case .object(let children) = value else {
          throw invalid("Provide an object for \(key).")
        }
        for child in children.values { try validate(child) }
      case "items":
        try validate(value)
      case "additionalProperties":
        if case .bool = value { continue }
        try validate(value)
      case "anyOf":
        guard case .array(let alternatives) = value, !alternatives.isEmpty else {
          throw invalid("Provide a nonempty array for anyOf.")
        }
        for branch in alternatives { try validate(branch) }
      case "$ref":
        guard case .string(let ref) = value, ref.hasPrefix("#/") else {
          throw invalid("Use a local JSON Schema reference.")
        }
      default:
        throw invalid("Unsupported JSON Schema keyword: \(key).")
      }
    }
  }
}

// MARK: - GuidedTokenizerCache

private actor GuidedTokenizerCache {
  struct Vocabulary: Sendable {
    let tokenizer: GrammarTokenizer
    let whitespaceBias: MaterializedArray
    let whitespaceIDs: Set<Int>
  }

  static let shared = GuidedTokenizerCache()
  private weak var owner: ModelContainer?
  private var cached: Vocabulary?

  func vocabulary(for container: ModelContainer) async throws -> Vocabulary {
    if owner === container, let cached { return cached }
    let tokenizer = await container.tokenizer
    let vocabulary = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
    guard let eos = tokenizer.eosTokenId, vocabulary.vocab.indices.contains(eos) else {
      throw ResponseFormat.invalid("This tokenizer lacks a usable end-of-sequence token.")
    }
    let grammar = try GrammarTokenizer(
      vocab: vocabulary.vocab, vocabType: vocabulary.vocabType, eosTokenId: Int32(eos))
    let whitespace = WhitespaceTokenBias.compute(tokenizer: tokenizer)
    let result = Vocabulary(
      tokenizer: grammar,
      whitespaceBias: whitespace.bias.materialized(),
      whitespaceIDs: whitespace.tokenIDs)
    owner = container
    cached = result
    return result
  }
}

// MARK: - GuidedChat

struct GuidedChat: Sendable {
  let constraint: GrammarConstraint
  let output: ChatConstraint
  let parameters: GenerateParameters
  private let vocabulary: GuidedTokenizerCache.Vocabulary
  var maximum: Int
  let cache: KVCacheConfiguration?

  static func prepare(
    _ request: ChatCompletionRequest,
    reasoning: ChatReasoning,
    container: ModelContainer,
    config: ServerConfig,
    speculative: Bool
  ) async throws -> GuidedChat? {
    let samplingDefaults = config.flint ? config : nil
    let tokenLimit = request.generationSettings(in: config).maxTokens
    guard let selectedOutput = try ChatConstraint.select(request) else { return nil }
    if request.normalizeGreedy == true {
      throw ChatConstraint.invalid(
        .normalizeGreedy, "Use normalize_greedy without constrained decoding.")
    }
    if request.ignoreEOS == true {
      throw ChatConstraint.invalid(.ignoreEOS, "Constrained output cannot use ignore_eos.")
    }
    guard tokenLimit > 0 else { throw ResponseFormat.invalid("Provide a positive max_tokens.") }
    guard !speculative, !config.turboKV, request.kvBits == nil else {
      throw ResponseFormat.invalid(
        "Constrained output requires standard decoding and uncompressed caches.")
    }
    guard request.stop?.values.isEmpty != false, request.logprobs != true,
      reasoning.budget == nil, reasoning.thinking?.value != true
    else {
      throw ResponseFormat.invalid(
        "Constrained output cannot combine stop sequences, logprobs or thinking.")
    }
    let temperature = request.samplingTemperature ?? samplingDefaults?.temp ?? 0
    let filters = request.samplingFilters(in: samplingDefaults)
    let topP = filters.topP
    let topK = filters.topK
    let minP = filters.minP
    guard temperature.isFinite, temperature >= 0, topP > 0, topP <= 1,
      minP >= 0, minP <= 1, topK >= 0, request.repetitionPenalty ?? 1 == 1,
      request.frequencyPenalty ?? 0 == 0, request.presencePenalty ?? 0 == 0
    else {
      throw ResponseFormat.invalid(
        "Use valid temperature, top_p, min_p and top_k without penalties.")
    }
    let loadedVocabulary = try await GuidedTokenizerCache.shared.vocabulary(for: container)
    var settings = GenerateParameters(
      temperature: temperature,
      topP: topP,
      topK: min(topK, loadedVocabulary.tokenizer.vocabSize),
      minP: minP,
      seed: samplingSeed(request.seed))
    settings.recurrentState = config.stateFormat
    settings.attentionFormat = config.attentionFormat
    settings.serverPenalties = ServerPenalties.self
    let grammar = try selectedOutput.compile(loadedVocabulary.tokenizer)
    let capacity = try config.rotatingCapacity.map { limit in
      KVCacheConfiguration(capacity: try .init(maxTokens: limit))
    }
    return GuidedChat(
      constraint: grammar,
      output: selectedOutput,
      parameters: settings,
      vocabulary: loadedVocabulary,
      maximum: tokenLimit,
      cache: capacity)
  }

  struct Result: Sendable {
    let content: String
    let count: Int
    let reason: String
    let call: ToolCallResponse?
  }

  func generate(
    input: LMInput,
    container: ModelContainer,
    prefill: PrefillParameters,
    firstEmission: (@Sendable (Int) -> Void)? = nil,
    beforeNextToken: (@Sendable () async -> Void)? = nil,
    emit: @escaping @Sendable (String) -> Void
  ) async throws -> Result {
    log.debug("guided.generation_started")
    if let beforeNextToken {
      let (prepared, modelID) = try await prepareSession(
        input: input,
        container: container,
        prefill: prefill,
        firstEmission: firstEmission)
      let session = prepared.value
      defer { session.finalize() }
      let checkModel: @Sendable (ModelContext) throws -> Void = { context in
        try Task.checkCancellation()
        guard ObjectIdentifier(context.model) == modelID else {
          throw ModelFactoryError.invalidConfiguration(
            "The model changed during guided generation. Restart the request.")
        }
      }
      return try await collect(emit: emit) { publish in
        while try session.canAdvance() {
          await beforeNextToken()
          try Task.checkCancellation()
          try await container.perform { try checkModel($0) }
          try Task.checkCancellation()
          guard let tokens = try session.sample(publish) else { break }
          try await container.perform(nonSendable: session.forward) { context, forward in
            // Another request can replace the model during sampling or emission.
            try checkModel(context)
            try forward(context.model, tokens)
          }
        }
        return try session.finish(publish)
      }
    }
    return try await container.perform { context in
      try await collect(emit: emit) { publish in
        try GuidedGenerationLoop.run(
          input: input,
          context: context,
          constraint: constraint,
          maxTokens: maximum,
          vocabSize: vocabulary.tokenizer.vocabSize,
          kvCache: cache,
          recurrentState: parameters.recurrentState,
          attentionFormat: parameters.attentionFormat,
          whitespaceBias: vocabulary.whitespaceBias,
          whitespaceTokenIDs: vocabulary.whitespaceIDs,
          logitSampler: parameters.sampler(),
          prefill: prefill,
          firstEmission: firstEmission,
          emit: publish)
      }
    }
  }

  private func prepareSession(
    input: LMInput,
    container: ModelContainer,
    prefill: PrefillParameters,
    firstEmission: (@Sendable (Int) -> Void)?
  ) async throws -> (GenerationStep<GuidedGenerationLoop.Session>, ObjectIdentifier) {
    try await container.perform(nonSendable: input) { context, prompt in
      try Task.checkCancellation()
      let session = try GuidedGenerationLoop.prepare(
        input: prompt,
        context: context,
        constraint: constraint,
        maxTokens: maximum,
        vocabSize: vocabulary.tokenizer.vocabSize,
        kvCache: cache,
        recurrentState: parameters.recurrentState,
        attentionFormat: parameters.attentionFormat,
        whitespaceBias: vocabulary.whitespaceBias,
        whitespaceTokenIDs: vocabulary.whitespaceIDs,
        logitSampler: parameters.sampler(),
        prefill: prefill,
        firstEmission: firstEmission,
        settleCache: true)
      return (GenerationStep(session), ObjectIdentifier(context.model))
    }
  }

  private func collect(
    emit: @escaping @Sendable (String) -> Void,
    run: ((String) -> Bool) async throws -> Int
  ) async throws -> Result {
    var text = ""
    do {
      let count = try await run { delta in
        text += delta
        if !output.callsTool, !delta.isEmpty { emit(delta) }
        return !Task.isCancelled
      }
      try Task.checkCancellation()
      let call = try output.finish(text)
      return Result(
        content: call == nil ? text : "",
        count: count,
        reason: call == nil ? "stop" : "tool_calls",
        call: call)
    } catch GuidedGenerationError.incompleteOutput {
      try Task.checkCancellation()
      return Result(
        content: output.callsTool ? "" : text,
        count: maximum,
        reason: "length",
        call: nil)
    }
  }
}
