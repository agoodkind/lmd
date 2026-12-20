//
//  DecisionScorer.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import MLX
import MLXLMCommon

struct DecisionScorer: Sendable {
  typealias Fields = [String: JSONValue]

  static let maxBatchTokens = 1_048_576
  private static let judgmentOptionCounts = 2...16
  private static let maxLabelLength = 3
  private static let logitsRank = 3

  let modelID: String
  let limit: Int?
  let prefillSize: Int
  var stateFormat: RecurrentStatePrecision = .fp32
  var attentionFormat: AttentionCacheFormat?

  func scoringCache(_ model: any LanguageModel) throws -> [KVCache] {
    guard stateFormat == .bf16 || attentionFormat != nil else {
      return try model.newCache(parameters: nil)
    }
    var parameters = GenerateParameters()
    parameters.recurrentState = stateFormat
    parameters.attentionFormat = attentionFormat
    return try model.newCache(parameters: parameters)
  }

  struct Prompt {
    let tokens: [Int]
    let answers: [Int]
    let digest: String
  }

  struct Judgment: Decodable {
    struct Option: Decodable {
      let id: String
      let description: String
    }

    let id: String
    let state: JSONValue
    let question: String
    let options: [Option]
  }

  func run(_ data: Data, systemOne: Bool, container: ModelContainer) async throws -> Data {
    try await container.perform { context in
      let fields =
        try systemOne
        ? systemAnswers(data, context: context)
        : judgment(data, context: context)
      return try JSONEncoder().encode(fields)
    }
  }

  private func judgment(_ data: Data, context: ModelContext) throws -> Fields {
    let start = ContinuousClock.now
    let decoder = JSONDecoder()
    let fields = try decoder.decode(Fields.self, from: data)
    let allowed = [
      "id", "model", "state", "question", "options", "timeout", "priority", "cache_salt",
    ]
    if let key = fields.keys.first(where: { !allowed.contains($0) }) {
      throw ScoringError(key, "Judgments do not accept \(key).")
    }
    let row = try decoder.decode(Judgment.self, from: data)
    guard !row.id.isEmpty, !row.question.isEmpty, Self.valid(row.state, nonempty: true) else {
      throw ScoringError("state", "Provide a nonempty id, state and question.")
    }
    let ids = row.options.map(\.id)
    guard Self.judgmentOptionCounts.contains(ids.count), Set(ids).count == ids.count else {
      throw ScoringError("options", "Provide 2 to 16 options with unique IDs.")
    }
    let prompt = try prepare(
      state: row.state,
      question: .string(row.question),
      descriptions: row.options.map { .string($0.description) },
      labels: nil,
      tokenizer: context.tokenizer)
    let beforeForward = ContinuousClock.now
    let logits = try score(prompt, model: context.model)
    let finish = ContinuousClock.now
    let count = JSONValue.int(prompt.tokens.count)
    return [
      "id": .string(row.id), "model": .object(["id": .string(modelID)]),
      "option_ids": .array(ids.map(JSONValue.string)),
      "option_logits": .array(logits.map(JSONValue.double)),
      "probabilities": .array(Self.probabilities(logits).map(JSONValue.double)),
      "answer_token_ids": .array(prompt.answers.map(JSONValue.int)),
      "prompt_sha256": .string(prompt.digest), "prompt_version": .string("direct-options-v1"),
      "readout": .string("Final prompt logits for the answer tokens"),
      "probability_status": .string("Softmax over the listed options without calibration"),
      "input_tokens": count,
      "forward_seconds": .double((finish - beforeForward) / .seconds(1)),
      "total_seconds": .double((finish - start) / .seconds(1)),
      "usage": .object([
        "prompt_tokens": count, "total_tokens": count, "completion_tokens": .int(0),
      ]),
    ]
  }

  static func valid(_ value: JSONValue, nonempty: Bool = false) -> Bool {
    switch value {
    case .string(let text): return !nonempty || !text.isEmpty
    case .object(let fields): return !nonempty || !fields.isEmpty
    case .array(let values): return !nonempty || !values.isEmpty
    default: return false
    }
  }

  private func slots(count: Int, fixed: Bool, tokenizer: any Tokenizer) throws -> [(String, Int)] {
    let letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".map(String.init)
    var choices: [(String, Int)] = []
    var prefixes = [""]
    for _ in 1...Self.maxLabelLength {
      for prefix in prefixes {
        try Task.checkCancellation()
        for letter in letters {
          let label = prefix + letter
          let ids = tokenizer.encode(text: label, addSpecialTokens: false)
          guard ids.count == 1, let id = ids.first, tokenizer.decode(tokenIds: ids) == label else {
            if fixed {
              throw ScoringError("options", "The tokenizer cannot encode \(label) as one token.")
            }
            continue
          }
          choices.append((label, id))
          if choices.count == count { return choices }
        }
      }
      prefixes = prefixes.flatMap { prefix in letters.map { prefix + $0 } }
    }
    throw ScoringError("options", "This tokenizer cannot represent all choices as single tokens.")
  }

  func prepare(
    state: JSONValue,
    question: JSONValue?,
    descriptions: [JSONValue],
    labels: [String]?,
    tokenizer: any Tokenizer
  ) throws -> Prompt {
    let choices = try slots(count: descriptions.count, fixed: labels == nil, tokenizer: tokenizer)
    let instruction = labels == nil ? "letter" : "slot"
    // SemIf direct-options-v1 uses this fixed instruction for the decision boundary.
    let system =
      "Apply the supplied criterion to the supplied evidence. Choose exactly one "
      + "listed option. Respond with only its uppercase \(instruction), with no explanation or reasoning."
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    func json(_ value: JSONValue) throws -> String {
      let bytes = try encoder.encode(value)
      guard var encoded = String(data: bytes, encoding: .utf8) else {
        throw ScoringError("state", "Cannot encode the evidence as UTF-8.")
      }
      encoded = encoded.replacingOccurrences(of: "<|", with: "\\u003c|")
      return encoded
    }
    var parts = [try "\"evidence\": \(json(state))"]
    if let question, question != .null { parts.append(try "\"criterion\": \(json(question))") }
    let options = try descriptions.indices.map { index in
      let label = choices[index].0
      let key: String
      if let labels {
        key = try "\"slot\": \"\(label)\", \"label\": \(json(.string(labels[index])))"
      } else {
        key = "\"letter\": \"\(label)\""
      }
      return try "{\(key), \"description\": \(json(descriptions[index]))}"
    }
    parts.append("\"options\": [\(options.joined(separator: ", "))]")
    let tokens = try tokenizer.applyChatTemplate(
      messages: [
        ["role": "system", "content": system],
        ["role": "user", "content": "{\(parts.joined(separator: ", "))}"],
      ],
      tools: nil,
      additionalContext: ["enable_thinking": false])
    guard !tokens.isEmpty, tokens.count <= (limit ?? Int.max) else {
      throw ScoringError("state", "The prompt must fit the model context.")
    }
    let rendered = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
    for (label, id) in choices {
      try Task.checkCancellation()
      guard tokenizer.encode(text: rendered + label, addSpecialTokens: false) == tokens + [id]
      else {
        throw ScoringError("options", "The tokenizer merges \(label) with the prompt.")
      }
    }
    let digest = SHA256.hash(data: Data(rendered.utf8)).map { String(format: "%02x", $0) }.joined()
    return Prompt(tokens: tokens, answers: choices.map(\.1), digest: digest)
  }

  func promptLogits(
    tokens: [Int],
    model: any LanguageModel,
    cache: [KVCache],
    state: LMOutput.State? = nil,
    image: LMInput.ProcessedImage? = nil
  ) throws -> MLXArray {
    try Task.checkCancellation()
    let input = LMInput(text: .init(tokens: MLXArray(tokens)), image: image)
    switch try model.prepare(
      input, cache: cache, state: state, prefill: .init(stepSize: prefillSize))
    {
    case .logits(let output):
      return output.logits
    case .tokens(let text):
      guard image == nil else {
        throw ScoringError("images", "The model did not prepare the supplied images.")
      }
      return model(text[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: state).logits
    }
  }

  func score(_ prompt: Prompt, model: any LanguageModel) throws -> [Double] {
    try Task.checkCancellation()
    let cache = try scoringCache(model)
    let logits = try promptLogits(tokens: prompt.tokens, model: model, cache: cache)
    guard logits.ndim == Self.logitsRank,
      prompt.answers.allSatisfy({ $0 >= 0 && $0 < logits.dim(-1) })
    else {
      throw ScoringError("model", "This model cannot score the requested token IDs.")
    }
    let values = take(logits[0, -1], MLXArray(prompt.answers), axis: 0).asArray(Float.self)
    guard values.allSatisfy(\.isFinite) else {
      throw ScoringError("model", "The model returned nonfinite scores.")
    }
    return values.map(Double.init)
  }

  static func letterLogProbabilities(_ logits: MLXArray, ids: [Int]) throws -> [Double] {
    guard logits.ndim == Self.logitsRank, logits.dim(0) == 1, logits.dim(1) > 0,
      ids.allSatisfy({ (0..<logits.dim(-1)).contains($0) })
    else {
      throw ScoringError("model", "This model cannot score the answer letters.")
    }
    let row = logits[0, -1].asType(.float32)
    let selected = take(row - logSumExp(row, axis: -1), MLXArray(ids), axis: 0)
    try checkedEval(selected)
    try Task.checkCancellation()
    return selected.asArray(Float.self).map(Double.init)
  }

  static func probabilities(_ logits: [Double], minimumMass: Double? = nil) -> [Double] {
    guard let peak = logits.max(), peak.isFinite else { return [] }
    let weights = logits.map { exp($0 - peak) }
    let sum = weights.reduce(0, +)
    if let minimumMass, exp(peak) * sum < minimumMass { return [] }
    return weights.map { $0 / sum }
  }

  static func optionGroups<T>(_ options: [T], width: Int) -> [[T]] {
    let count = (options.count + width - 1) / width
    guard count > 1 else { return [options] }
    let size = (options.count + count - 1) / count
    return stride(from: 0, to: options.count, by: size).map { start in
      Array(options[start..<min(start + size, options.count)])
    }
  }

  static func winner(_ probabilities: [Double]) -> Int {
    var best = 0
    for index in probabilities.indices where probabilities[index] > probabilities[best] {
      best = index
    }
    return best
  }

  static func compose(_ parts: [[Double]], winners: [Double]) -> [Double] {
    var combined: [Double] = []
    for (probabilities, share) in zip(parts, winners) {
      let best = probabilities[winner(probabilities)]
      combined.append(contentsOf: probabilities.map { share * $0 / best })
    }
    let total = combined.reduce(0, +)
    return combined.map { $0 / total }
  }

  static func letterAnswer(
    type: Question.Kind, keys: [String], criteria: JSONValue?, probabilities: [Double]
  ) -> JSONValue {
    let best = winner(probabilities)
    let distribution = Dictionary(
      uniqueKeysWithValues: zip(keys, probabilities.map(JSONValue.double)))
    var result: Fields = ["type": .string(type.rawValue), "probabilities": .object(distribution)]
    let count = Double(probabilities.count)
    if type == .choice {
      result["choice"] = .string(keys[best])
      result["confidence"] = .double(
        probabilities.count == 1 ? 1 : max(0, (count * probabilities[best] - 1) / (count - 1)))
    } else {
      var expectation = 0.0
      var spread = 0.0
      var uniformSpread = 0.0
      let endpoints = 2.0
      let midpoint = (count - 1) / endpoints
      for index in probabilities.indices {
        expectation += Double(index) * probabilities[index]
        spread += Double(abs(index - best)) * probabilities[index]
        uniformSpread += abs(Double(index) - midpoint) / count
      }
      result["score"] = .double(expectation)
      result["confidence"] = .double(max(0, 1 - spread / uniformSpread))
      if case .array(let levels) = criteria {
        result["legend"] = .object(Dictionary(uniqueKeysWithValues: zip(keys, levels)))
      }
    }
    return .object(result)
  }
}
