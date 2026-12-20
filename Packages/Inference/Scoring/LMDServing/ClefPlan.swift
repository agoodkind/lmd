//
//  ClefPlan.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//
//  This implementation adapts oMLX 0.8.6rc1 models/clef.py under Apache-2.0.

import Foundation
import MLXLMCommon
import MLXVLM

struct ClefPlan {
  static let maximumTokens = 16_384
  private static let questionCount = 1...64
  private static let optionCount = 1...255

  private struct Truncation: Decodable {
    let enabled: Bool

    init(from decoder: Decoder) throws {
      enabled = try decoder.singleValueContainer().decode(Bool.self)
    }
  }

  private struct Request: Decodable {
    let model: String
    let state: String
    let questions: [String: DecisionScorer.Question]
    let questionOrder: [String]
    let images: [String]?
    let videos: [String]?
    let truncate: Truncation?

    enum CodingKeys: String, CodingKey {
      case model, state, questions, images, videos, truncate
      case questionOrder = "question_order"
    }
  }

  struct Option {
    let key: String
    let description: String?
    var span: Range<Int>
  }

  struct Field {
    let id: String
    let kind: DecisionScorer.Question.Kind
    var span: Range<Int>
    var options: [Option]

    private static let scoreType: Int32 = 2

    var typeID: Int32 {
      switch kind {
      case .noul: return 0
      case .choice: return 1
      case .score: return Self.scoreType
      }
    }

    func answer(_ probabilities: [Double]) -> JSONValue {
      if kind == .noul {
        return .object(["type": .string("noul"), "noul": .double(probabilities[0])])
      }
      let distribution = zip(options, probabilities).map { ($0.key, JSONValue.double($1)) }
      var best = 0
      for index in probabilities.indices where probabilities[index] > probabilities[best] {
        best = index
      }
      var values: [String: JSONValue] = [
        "type": .string(kind.rawValue), "confidence": .double(probabilities[best]),
        "probabilities": .object(Dictionary(uniqueKeysWithValues: distribution)),
      ]
      if kind == .choice {
        values["choice"] = .string(options[best].key)
      } else {
        let legend = options.map { ($0.key, $0.description.map(JSONValue.string) ?? .null) }
        values["legend"] = .object(Dictionary(uniqueKeysWithValues: legend))
        let expected = probabilities.enumerated().reduce(0.0) { total, level in
          total + Double(level.offset) * level.element
        }
        values["score"] = .double(expected)
      }
      return .object(values)
    }
  }

  let model: String
  let tokens: [Int]
  let fields: [Field]
  let image: LMInput.ProcessedImage?

  private static func options(_ question: DecisionScorer.Question) throws -> [(String, String?)] {
    func text(_ value: JSONValue) throws -> String? {
      switch value {
      case .null: return nil
      case .string(let text): return text
      default: throw ScoringError("criteria", "Use text or null for a Clef description.")
      }
    }
    switch question.type {
    case .noul:
      guard case .object(let labels) = question.criteria ?? .object([:]),
        Set(labels.keys).isSubset(of: ["true", "false"])
      else {
        throw ScoringError("criteria", "Use true and false labels for a Clef predicate.")
      }
      let defaults = [
        ("true", "The proposition is true or the answer is yes."),
        ("false", "The proposition is false or the answer is no."),
      ]
      return try defaults.map { key, fallback in
        (key, try text(labels[key] ?? .string(fallback)))
      }
    case .choice:
      guard case .object(let choices) = question.criteria, optionCount.contains(choices.count)
      else {
        throw ScoringError("criteria", "Provide 1 to 255 Clef choices.")
      }
      let keys = choices.keys.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) }
      return try keys.map { ($0, try text(choices[$0] ?? .null)) }
    case .score:
      guard case .array(let levels) = question.criteria, optionCount.contains(levels.count) else {
        throw ScoringError("criteria", "Provide 1 to 255 Clef score levels.")
      }
      return try levels.enumerated().map { (String($0.offset), try text($0.element)) }
    }
  }

  private static func schema(
    for request: Request, maximum: Int, encode: (String) -> [Int]
  ) throws -> (tokens: [Int], fields: [Field]) {
    var schema = encode("\n\nSCHEMA FIELDS:\n")
    var ordered = [Field]()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    for (index, id) in request.questionOrder.enumerated() {
      try Task.checkCancellation()
      guard !id.isEmpty, let question = request.questions[id] else {
        throw ScoringError("questions", "Name every Clef question.")
      }
      let instruction: String
      switch question.instructions {
      case nil, .null, .string(""): instruction = id
      case .string(let value): instruction = value
      default: throw ScoringError("instructions", "Provide text instructions for Clef.")
      }
      schema += encode(
        "\nFIELD \(index + 1)\nID: \(id)\nTYPE: \(question.type.rawValue)\nINSTRUCTION: ")
      let start = schema.count
      schema += encode(instruction)
      guard schema.count > start else {
        throw ScoringError("instructions", "Empty Clef instruction span.")
      }
      let span = start..<schema.count
      schema += encode("\nALLOWED OPTIONS:\n")
      var options = [Option]()
      for (key, description) in try Self.options(question) {
        try Task.checkCancellation()
        schema += encode("OPTION \(options.count + 1): ")
        var semantics = ["option_id": key]
        semantics["description"] = description
        guard let json = String(data: try encoder.encode(semantics), encoding: .utf8) else {
          throw ScoringError("criteria", "Cannot encode the Clef option as UTF-8.")
        }
        let optionStart = schema.count
        schema += encode(json)
        guard schema.count > optionStart else {
          throw ScoringError("criteria", "Empty Clef option span.")
        }
        options.append(Option(key: key, description: description, span: optionStart..<schema.count))
        schema += encode("\n")
        guard schema.count <= maximum else { throw DecisionScorer.ClefContextLimit() }
      }
      schema += encode("END FIELD\n")
      ordered.append(Field(id: id, kind: question.type, span: span, options: options))
    }
    return (schema, ordered)
  }

  private static func imageInput(
    _ urls: [String]?,
    context: ModelContext?,
    available: Int,
    text: [[Int]],
    encode: (String) -> [Int]
  ) throws -> (tokens: [Int], image: LMInput.ProcessedImage?) {
    guard let urls, !urls.isEmpty else { return ([], nil) }
    guard let context, let vision = context.model as? MLXVLM.Qwen35 else {
      throw ScoringError("images", "Load a Qwen3.5 vision backbone to score images with Clef.")
    }
    let config = vision.config
    let marker = [config.visionStartTokenId, config.imageTokenId, config.visionEndTokenId]
    let reserved = Set(marker + [config.videoTokenId])
    guard reserved.count == marker.count + 1, config.imageTokenId == config.imageTokenIndex,
      config.videoTokenId == config.videoTokenIndex,
      encode("<|vision_start|><|image_pad|><|vision_end|>") == marker
    else {
      throw ScoringError("model", "Match the Clef vision markers to the tokenizer.")
    }
    guard text.allSatisfy({ !$0.contains(where: reserved.contains) })
    else {
      throw ScoringError("images", "Use the images field instead of inserting vision markers.")
    }
    // Clef places consecutive image blocks and one newline before the truncatable state.
    let newline = encode("\n")
    guard urls.count <= (available - newline.count) / marker.count else {
      throw DecisionScorer.ClefContextLimit()
    }
    let markers = Array(repeating: marker, count: urls.count).flatMap(\.self) + newline
    let images = try DecisionImages(
      urls, context: context, limit: available - markers.count + urls.count)
    let ids = try images.expand(markers, imageTokenID: config.imageTokenId, limit: available)
    return (ids, images.processed)
  }

  init(data: Data, tokenizer: any Tokenizer, limit: Int, context: ModelContext? = nil) throws {
    let request = try JSONDecoder().decode(Request.self, from: data)
    guard !request.model.isEmpty, Self.questionCount.contains(request.questions.count),
      request.questionOrder.count == request.questions.count,
      Set(request.questionOrder) == Set(request.questions.keys)
    else {
      throw ScoringError(
        "question_order", "List each of the 1 to 64 Clef question IDs once in question_order.")
    }
    guard request.videos?.isEmpty != false else {
      throw ScoringError("videos", "Clef does not accept videos.")
    }
    let maximum = min(Self.maximumTokens, limit)
    func encode(_ text: String) -> [Int] {
      tokenizer.encode(text: text, addSpecialTokens: false)
    }

    // Clef tokenizes each fragment independently and pools only instructions and option JSON.
    let system =
      "Read the complete state and schema. Decide every field jointly. Each answer "
      + "must be exactly one of that field's allowed options."
    let prefix = encode("<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\nSTATE:\n")
    let suffix = encode(
      "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")
    let (schema, ordered) = try Self.schema(for: request, maximum: maximum, encode: encode)
    let available = maximum - prefix.count - schema.count - suffix.count
    guard available >= 0 else { throw DecisionScorer.ClefContextLimit() }
    let state = encode(request.state)
    var ids = prefix
    let media = try Self.imageInput(
      request.images,
      context: context,
      available: available,
      text: [state, schema],
      encode: encode)
    ids += media.tokens
    image = media.image
    let remaining = maximum - ids.count - schema.count - suffix.count
    guard request.truncate?.enabled != false || state.count <= remaining else {
      throw DecisionScorer.ClefContextLimit()
    }
    ids.append(contentsOf: state.prefix(remaining))
    let offset = ids.count
    ids += schema
    ids += suffix
    func shift(_ range: Range<Int>) -> Range<Int> {
      (range.lowerBound + offset)..<(range.upperBound + offset)
    }
    var shifted = ordered
    for field in shifted.indices {
      shifted[field].span = shift(shifted[field].span)
      for option in shifted[field].options.indices {
        shifted[field].options[option].span = shift(shifted[field].options[option].span)
      }
    }
    self.model = request.model
    self.fields = shifted
    self.tokens = ids
  }

  func response(_ probabilities: [[Double]]) throws -> Data {
    var answers: [String: JSONValue] = [:]
    for (field, weights) in zip(fields, probabilities) { answers[field.id] = field.answer(weights) }
    let result: [String: JSONValue] = [
      "model": .string(model), "answers": .object(answers), "readout": .string("clef"),
      "usage": .object(["input_tokens": .int(tokens.count), "output_tokens": .int(0)]),
    ]
    return try JSONEncoder().encode(result)
  }
}
