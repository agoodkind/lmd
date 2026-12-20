//
//  DecisionScorer+SystemOne.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

extension DecisionScorer {
  private static let systemQuestionCounts = 1...64

  struct SystemRequest: Decodable {
    let model: String
    let state: JSONValue
    let decisionsAPI: Bool
    let questionOrder: [String]?
    let images: [JSONValue]?
    let videos: [JSONValue]?
    let inputParts: [JSONValue]?
    let audio: JSONValue?
    let audios: [JSONValue]?
    let questions: [String: Question]

    enum CodingKeys: String, CodingKey {
      case model, state, images, videos, audio, audios, questions
      case decisionsAPI = "decisions_api"
      case questionOrder = "question_order"
      case inputParts = "input_parts"
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      model = try fields.decode(String.self, forKey: .model)
      state = try fields.decode(JSONValue.self, forKey: .state)
      decisionsAPI = try fields.decodeIfPresent(Bool.self, forKey: .decisionsAPI) ?? false
      questionOrder = try fields.decodeIfPresent([String].self, forKey: .questionOrder)
      images = try fields.decodeIfPresent([JSONValue].self, forKey: .images)
      videos = try fields.decodeIfPresent([JSONValue].self, forKey: .videos)
      inputParts = try fields.decodeIfPresent([JSONValue].self, forKey: .inputParts)
      audio = try fields.decodeIfPresent(JSONValue.self, forKey: .audio)
      audios = try fields.decodeIfPresent([JSONValue].self, forKey: .audios)
      questions = try fields.decode([String: Question].self, forKey: .questions)
    }
  }

  struct Question: Decodable {
    enum Kind: String, Decodable { case noul, choice, score }

    private static let optionCounts = 1...255

    enum CodingKeys: String, CodingKey {
      case type, instructions, criteria
      case choiceOrder = "choice_order"
      case scoreLabels = "score_labels"
      case scoreDescriptions = "score_descriptions"
    }

    let type: Kind
    let instructions: JSONValue?
    let criteria: JSONValue?
    let choiceOrder: [String]?
    let scoreLabels: [String]?
    let scoreDescriptions: [String]?

    func domain() throws -> [(String, JSONValue)] {
      if let instructions, !DecisionScorer.valid(instructions) {
        throw ScoringError("instructions", "Use text, an object or an array.")
      }
      switch type {
      case .score:
        guard case .array(let levels) = criteria, Self.optionCounts.contains(levels.count),
          levels.allSatisfy({ DecisionScorer.valid($0) })
        else {
          throw ScoringError("criteria", "Provide 1 to 255 score descriptions.")
        }
        return levels.enumerated().map { (String($0.offset), $0.element) }
      case .choice, .noul:
        guard case .object(let names) = criteria ?? .object([:]) else {
          throw ScoringError("criteria", "Provide an object of answer descriptions.")
        }
        let keys = type == .noul ? ["true", "false"] : names.keys.sorted()
        guard Self.optionCounts.contains(keys.count) else {
          throw ScoringError("criteria", "Provide 1 to 255 choices.")
        }
        return try keys.map { key in
          guard let value = names[key], value != .null else { return (key, .string(key)) }
          guard DecisionScorer.valid(value) else {
            throw ScoringError("criteria", "Use text, an object, an array or null.")
          }
          return (key, value)
        }
      }
    }
  }

  private struct PreparedQuestion {
    let id: String
    let type: Question.Kind
    let domain: [(String, JSONValue)]
    let prompt: Prompt?

    func answer(_ probabilities: [Double]) -> JSONValue {
      let labels = domain.map(\.0)
      var answer: Fields = ["type": .string(type.rawValue)]
      if type == .noul {
        answer["noul"] = .double(probabilities[0])
        return .object(answer)
      }
      let distribution = Dictionary(
        uniqueKeysWithValues: zip(labels, probabilities.map(JSONValue.double)))
      answer["probabilities"] = .object(distribution)
      let entropy = probabilities.filter { $0 > 0 }.reduce(0) { $0 - $1 * log($1) }
      let confidence = labels.count == 1 ? 1 : max(0, 1 - entropy / log(Double(labels.count)))
      answer["confidence"] = .double(confidence)
      if type == .choice {
        if let index = probabilities.indices.max(by: { probabilities[$0] < probabilities[$1] }) {
          answer["choice"] = .string(labels[index])
        }
      } else {
        let expected = probabilities.enumerated().reduce(0.0) { total, item in
          total + Double(item.offset) * item.element
        }
        answer["score"] = .double(expected)
        answer["legend"] = .object(Dictionary(uniqueKeysWithValues: domain))
      }
      return .object(answer)
    }
  }

  func systemAnswers(_ data: Data, context: ModelContext) throws -> Fields {
    let request = try JSONDecoder().decode(SystemRequest.self, from: data)
    guard request.videos?.isEmpty != false, request.audio == nil, request.audios?.isEmpty != false
    else {
      throw ScoringError("state", "Chat decisions accept text and still images.")
    }
    if request.decisionsAPI { return try chatDecisions(request, context: context) }
    guard request.images?.isEmpty != false, request.inputParts == nil else {
      throw ScoringError("images", "Use the Decisions API to score images with a chat model.")
    }
    guard !request.model.isEmpty, Self.valid(request.state),
      Self.systemQuestionCounts.contains(request.questions.count)
    else {
      throw ScoringError("questions", "Provide a model, state and 1 to 64 questions.")
    }
    var prepared: [PreparedQuestion] = []
    var inputCount = 0
    for (id, question) in request.questions.sorted(by: { $0.key < $1.key }) {
      let domain = try question.domain()
      let prompt: Prompt?
      if domain.count == 1 {
        prompt = nil
      } else {
        let value = try prepare(
          state: request.state,
          question: question.instructions,
          descriptions: domain.map(\.1),
          labels: domain.map(\.0),
          tokenizer: context.tokenizer)
        inputCount += value.tokens.count
        guard inputCount <= Self.maxBatchTokens else {
          throw ScoringError("questions", "The prompts exceed the batch token limit.")
        }
        prompt = value
      }
      prepared.append(.init(id: id, type: question.type, domain: domain, prompt: prompt))
    }
    var answers: Fields = [:]
    for question in prepared {
      let probabilities: [Double]
      if let prompt = question.prompt {
        probabilities = try Self.probabilities(score(prompt, model: context.model))
      } else {
        probabilities = [1]
      }
      answers[question.id] = question.answer(probabilities)
    }
    return [
      "model": .string(request.model), "answers": .object(answers),
      "usage": .object(["input_tokens": .int(inputCount), "output_tokens": .int(0)]),
    ]
  }
}
