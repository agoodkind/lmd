//
//  OpenJevReadout.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "OpenJevReadout")

// MARK: - OpenJevReadout

struct OpenJevReadout: Sendable {
  typealias Fields = DecisionScorer.Fields
  struct ContextLimit: Error {}

  private static let letters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
  private static let questionCount = 1...64
  private static let minimumLevels = 2
  private static let minimumProbability = 0.0001
  private static let maximumProbability = 0.9999
  private static let logitsRank = 3
  private static let flashReadout = 1.07
  private static let flashNoul = 1.074766
  private static let baseReadout = 0.85
  private static let baseNoul = 1.829074

  private let readoutTemperature: Double
  private let noulTemperature: Double
  private let letterIDs: [Int]
  private let maximum: Int?
  private let vocabulary: Int
  private let textContinuation: @Sendable () -> LMOutput.State

  private struct TextMetadata: Decodable {
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  private struct Metadata: Decodable {
    let modelType: String
    let textConfig: TextMetadata?
    let maxPositionEmbeddings: Int?

    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case textConfig = "text_config"
      case maxPositionEmbeddings = "max_position_embeddings"
    }
  }

  private static func nameHint(_ directory: URL) -> String {
    let parent = directory.deletingLastPathComponent()
    let repository = parent.deletingLastPathComponent().lastPathComponent
    let prefix = "models--"
    if parent.lastPathComponent == "snapshots", repository.hasPrefix(prefix) {
      let name = String(repository.dropFirst(prefix.count))
      if let separator = name.range(of: "--") {
        return name[separator.upperBound...].lowercased()
      }
      if !name.isEmpty { return name.lowercased() }
    }
    return directory.lastPathComponent.lowercased()
  }

  private static func hasFile(_ path: String, in directory: URL) -> Bool {
    let url = directory.appendingPathComponent(path).resolvingSymlinksInPath()
    do {
      return try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
    } catch {
      log.info(
        "openjev.marker_unavailable error=\((error as NSError).code, privacy: .public)")
      return false
    }
  }

  static func loadIfPresent(
    in container: ModelContainer, textContinuation: @escaping @Sendable () -> LMOutput.State
  ) async throws -> Self? {
    try await container.perform { context in
      guard case .directory(let directory) = context.configuration.id else { return nil }
      let vocabularySize: Int
      if let text = context.model as? MLXLLM.Qwen35Model {
        vocabularySize = text.vocabularySize
      } else if let vision = context.model as? MLXVLM.Qwen35, !vision.config.isHeadless {
        vocabularySize = vision.config.textConfiguration.vocabularySize
      } else {
        return nil
      }
      // The checkpoint marker identifies a release. SwiftLM never imports its Python helper.
      guard hasFile("helper/shim.py", in: directory) || nameHint(directory).contains("openjev"),
        !(hasFile("joint_head.safetensors", in: directory)
          && hasFile("joint_head_config.json", in: directory))
      else { return nil }
      let config = try JSONDecoder().decode(
        Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
      guard config.modelType == "qwen3_5" else { return nil }
      let ids = try letters.map { letter in
        guard
          let id = context.tokenizer.encode(text: String(letter), addSpecialTokens: false).first,
          (0..<vocabularySize).contains(id)
        else {
          throw ScoringError("model", "The tokenizer cannot encode every OpenJev letter.")
        }
        return id
      }
      guard Set(ids).count == letters.count else {
        throw ScoringError(
          "model", "OpenJev requires distinct tokens for A through Z and a through z.")
      }
      let flash = directory.path.lowercased().contains("openjev-flash-9b")
      return Self(
        readoutTemperature: flash ? flashReadout : baseReadout,
        noulTemperature: flash ? flashNoul : baseNoul,
        letterIDs: ids,
        maximum: config.textConfig?.maxPositionEmbeddings ?? config.maxPositionEmbeddings,
        vocabulary: vocabularySize,
        textContinuation: textContinuation)
    }
  }
}

// MARK: - OpenJevReadout

extension OpenJevReadout {
  private struct Request: Decodable {
    let model: String
    let state: JSONValue
    let questions: [String: Question]
    let images: [String]?
    let videos: [String]?
  }

  private struct Option {
    let key: String
    let description: String
  }

  private enum QuestionKeys: String, CodingKey {
    case type, instructions, criteria
    case choiceOrder = "choice_order"
  }

  private struct Question: Decodable {
    let type: DecisionScorer.Question.Kind
    let instructions: JSONValue
    let criteria: JSONValue?
    let choiceOrder: [String]?

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: QuestionKeys.self)
      type = try fields.decode(DecisionScorer.Question.Kind.self, forKey: .type)
      instructions = try fields.decode(JSONValue.self, forKey: .instructions)
      criteria = try fields.decodeIfPresent(JSONValue.self, forKey: .criteria)
      choiceOrder = try fields.decodeIfPresent([String].self, forKey: .choiceOrder)
    }

    func options() throws -> [Option] {
      func text(_ value: JSONValue?) throws -> String {
        switch value {
        case nil, .null: return ""
        case .string(let description): return description
        default: throw ScoringError("criteria", "Use text or null for each OpenJev description.")
        }
      }
      switch type {
      case .choice:
        guard case .object(let choices) = criteria, !choices.isEmpty,
          let order = choiceOrder, order.count == choices.count,
          Set(order) == Set(choices.keys)
        else {
          throw ScoringError(
            "choice_order", "List each OpenJev choice key exactly once in choice_order.")
        }
        return try order.map { Option(key: $0, description: try text(choices[$0])) }
      case .score:
        guard case .array(let levels) = criteria, levels.count >= OpenJevReadout.minimumLevels
        else {
          throw ScoringError("criteria", "Provide at least two ordered OpenJev levels.")
        }
        return try levels.enumerated().map { index, value in
          Option(key: String(index), description: try text(value))
        }
      case .noul:
        guard case .object(let labels) = criteria ?? .object([:]) else {
          throw ScoringError("criteria", "Provide an object for OpenJev noul criteria.")
        }
        let yes = try text(labels["true"])
        let no = try text(labels["false"])
        return [
          Option(key: "yes", description: yes.isEmpty ? "The statement is true." : yes),
          Option(key: "no", description: no.isEmpty ? "The statement is false." : no),
        ]
      }
    }

    func tokens(state: OpenJevState, options: [Option], tokenizer: any Tokenizer) throws -> [Int] {
      let suffix = type == .score ? " Rate along the ordered levels below (lowest first)." : ""
      let entries = zip(OpenJevReadout.letters, options).map { letter, option in
        OpenJevState.Entry(letter: letter, key: option.key, description: option.description)
      }
      let prompt = try state.prompt(instructions: instructions, suffix: suffix, options: entries)
      let content: any Sendable
      if state.image != nil {
        content = [["type": "image"], ["type": "text", "text": prompt]]
      } else {
        content = prompt
      }
      return try tokenizer.applyChatTemplate(
        messages: [["role": "user", "content": content]],
        tools: nil,
        additionalContext: ["enable_thinking": false])
    }

    func answer(_ options: [Option], probabilities: [Double], noulTemperature: Double)
      -> JSONValue
    {
      if type == .noul {
        let yes = min(
          OpenJevReadout.maximumProbability,
          max(OpenJevReadout.minimumProbability, probabilities[0]))
        let logOdds = Foundation.log(yes / (1 - yes)) / noulTemperature
        return .object(["type": .string("noul"), "noul": .double(1 / (1 + exp(-logOdds)))])
      }
      return DecisionScorer.letterAnswer(
        type: type, keys: options.map(\.key), criteria: criteria, probabilities: probabilities)
    }
  }

  private struct Group {
    let options: [Option]
    let tokens: [Int]
  }

  private struct Plan {
    let id: String
    let question: Question
    let groups: [Group]
  }

  private struct Batch {
    let context: ModelContext
    let limit: Int
    let vocabulary: Int
    let state: OpenJevState
    let images: DecisionImages
    var inputCount = 0

    var vision: MLXVLM.Qwen35? { context.model as? MLXVLM.Qwen35 }

    mutating func prepare(_ question: Question, options: [Option]) throws -> Group {
      try Task.checkCancellation()
      var tokens = try question.tokens(state: state, options: options, tokenizer: context.tokenizer)
      guard !tokens.isEmpty, tokens.allSatisfy({ (0..<vocabulary).contains($0) }) else {
        throw ScoringError("model", "The OpenJev tokenizer returned an invalid prompt.")
      }
      let remaining = min(limit, DecisionScorer.maxBatchTokens - inputCount)
      guard tokens.count <= remaining else { throw ContextLimit() }
      if images.processed != nil, let config = vision?.config {
        let marker = config.imageTokenId
        guard marker == config.imageTokenIndex,
          let index = tokens.firstIndex(of: marker), index > 0, index + 1 < tokens.count,
          tokens[index - 1] == config.visionStartTokenId,
          tokens[index + 1] == config.visionEndTokenId,
          tokens.count(where: { $0 == config.visionStartTokenId }) == 1,
          tokens.count(where: { $0 == config.visionEndTokenId }) == 1,
          !tokens.contains(config.videoTokenId)
        else {
          throw ScoringError("images", "Use a Qwen3.5 template with a single framed image.")
        }
        tokens = try images.expand(tokens, imageTokenID: marker, limit: remaining)
      }
      inputCount += tokens.count
      return Group(options: options, tokens: tokens)
    }

    func visual(_ tokens: [Int], cache: [KVCache], scorer: DecisionScorer) throws -> LMOutput {
      try Task.checkCancellation()
      let input = LMInput(text: .init(tokens: MLXArray(tokens)), image: images.processed)
      guard
        case .logits(let output) = try context.model.prepare(
          input,
          cache: cache,
          state: nil,
          prefill: .init(stepSize: scorer.prefillSize))
      else { throw ScoringError("model", "Expected Qwen3.5 vision output.") }
      return output
    }
  }

  private struct Prefix {
    let tokens: ArraySlice<Int>
    let cache: [KVCache]
    let continuation: LMOutput.State?
  }

  private func sharedPrefix(_ plans: [Plan], batch: Batch, scorer: DecisionScorer) throws -> Prefix
  {
    let model = batch.context.model
    let vision = batch.vision
    let prompts = plans.flatMap { $0.groups.map(\.tokens) }
    // Keep at least one token for each option readout, including duplicate prompts.
    var shared = prompts.count > 1 ? prompts[0].count - 1 : 0
    for tokens in prompts.dropFirst() {
      let end = min(shared, tokens.count - 1)
      var index = 0
      while index < end, prompts[0][index] == tokens[index] { index += 1 }
      shared = index
      if shared == 0 { break }
    }
    // A shared image prefix must include the closing marker and its rotary position delta.
    if batch.images.processed != nil, let vision,
      !prompts[0].prefix(shared).contains(vision.config.visionEndTokenId)
    {
      shared = 0
    }
    let prefix = prompts[0].prefix(shared)
    var anchor: [KVCache] = []
    var continuation: LMOutput.State?
    if !prefix.isEmpty {
      anchor = try scorer.scoringCache(model)
      if batch.images.processed != nil {
        guard let position = try batch.visual(Array(prefix), cache: anchor, scorer: scorer).state
        else {
          throw ScoringError("model", "Missing OpenJev image continuation state.")
        }
        continuation = position
      } else {
        _ = try scorer.promptLogits(tokens: Array(prefix), model: model, cache: anchor)
        if vision != nil { continuation = textContinuation() }
      }
      try checkedEval(anchor)
    }

    return Prefix(tokens: prefix, cache: anchor, continuation: continuation)
  }

  private func predict(_ group: Group, batch: Batch, shared: Prefix, scorer: DecisionScorer) throws
    -> [Double]
  {
    let prefix = shared.tokens
    let model = batch.context.model
    try Task.checkCancellation()
    let warm =
      !prefix.isEmpty && group.tokens.count > prefix.count && group.tokens.starts(with: prefix)
    let cache: [KVCache]
    if warm {
      cache = shared.cache.map { $0.copy() }
    } else {
      cache = try scorer.scoringCache(model)
    }
    let tail = Array(group.tokens.dropFirst(warm ? prefix.count : 0))
    let logits: MLXArray
    if !warm, batch.images.processed != nil {
      logits = try batch.visual(tail, cache: cache, scorer: scorer).logits
    } else {
      logits = try scorer.promptLogits(
        tokens: tail,
        model: model,
        cache: cache,
        state: warm ? shared.continuation : nil)
    }
    guard logits.ndim == Self.logitsRank, logits.dim(0) == 1, logits.dim(1) > 0,
      logits.dim(-1) == vocabulary
    else {
      throw ScoringError("model", "Expected OpenJev vocabulary logits for one prompt.")
    }
    let ids = Array(letterIDs.prefix(group.options.count))
    let values = try DecisionScorer.letterLogProbabilities(logits, ids: ids)
    guard values.allSatisfy(\.isFinite) else {
      throw ScoringError("model", "OpenJev returned nonfinite option scores.")
    }
    return DecisionScorer.probabilities(values.map { $0 / readoutTemperature })
  }

  func evaluate(_ body: Data, context: ModelContext, scorer: DecisionScorer) throws
    -> Data
  {
    let request = try JSONDecoder().decode(Request.self, from: body)
    guard !request.model.isEmpty, Self.questionCount.contains(request.questions.count) else {
      throw ScoringError("questions", "Provide a model and 1 to 64 OpenJev questions.")
    }
    guard request.videos?.isEmpty != false else {
      throw ScoringError("videos", "OpenJev accepts text and one image.")
    }
    let state = try OpenJevState(request.state, images: request.images)
    let limit = min(maximum ?? Int.max, scorer.limit ?? Int.max)
    let images = try DecisionImages(
      state.image.map { [$0] } ?? [],
      context: context,
      limit: min(limit, DecisionScorer.maxBatchTokens))

    var batch = Batch(
      context: context,
      limit: limit,
      vocabulary: vocabulary,
      state: state,
      images: images)
    let ordered = request.questions.sorted { $0.key < $1.key }
    let plans = try ordered.map { id, question in
      let options = try question.options()
      let width = Self.letters.count
      guard options.count <= width * width else {
        throw ScoringError("criteria", "OpenJev requires one letter per group winner.")
      }
      let groups = try DecisionScorer.optionGroups(options, width: width).map { group in
        try batch.prepare(question, options: group)
      }
      return Plan(id: id, question: question, groups: groups)
    }

    let shared = try sharedPrefix(plans, batch: batch, scorer: scorer)
    var answers: Fields = [:]
    for plan in plans {
      let parts = try plan.groups.map { group in
        try predict(group, batch: batch, shared: shared, scorer: scorer)
      }
      var probabilities = parts[0]
      if parts.count > 1 {
        let winners = zip(plan.groups, parts).map { group, values in
          group.options[DecisionScorer.winner(values)]
        }
        let winnerGroup = try batch.prepare(plan.question, options: winners)
        let final = try predict(winnerGroup, batch: batch, shared: shared, scorer: scorer)
        probabilities = DecisionScorer.compose(parts, winners: final)
      }
      answers[plan.id] = plan.question.answer(
        plan.groups.flatMap(\.options),
        probabilities: probabilities,
        noulTemperature: noulTemperature)
    }
    let response: Fields = [
      "model": .string(request.model), "answers": .object(answers),
      "usage": .object(["input_tokens": .int(batch.inputCount), "output_tokens": .int(0)]),
    ]
    return try JSONEncoder().encode(response)
  }
}

// MARK: - DecisionScorer

extension DecisionScorer {
  func openJevAnswers(_ body: Data, container: ModelContainer, readout: OpenJevReadout) async throws
    -> Data
  {
    try await container.perform { context in
      try readout.evaluate(body, context: context, scorer: self)
    }
  }
}
