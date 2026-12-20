//
//  DecisionScorer+ChatDecisions.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

extension DecisionScorer {
  private static let letters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

  private static let maxSpellings = 2
  private static let minimumAnswerMass = 0.5
  private static let chatQuestionCounts = 1...200

  private struct ChatInput {
    private static let visionMarkerCount = 4
    private static let visionBlockLength = 3

    let state: String
    let parts: [[String: String]]
    let images: DecisionImages
    let vision: MLXVLM.Qwen35Configuration?
    let maximum: Int

    init(_ request: SystemRequest, context: ModelContext, limit: Int?) throws {
      guard !request.model.isEmpty, case .string(let text) = request.state else {
        throw ScoringError("state", "Provide a model and text state for chat decisions.")
      }
      state = text
      let urls = try (request.images ?? []).map { item -> String in
        guard case .string(let url) = item else {
          throw ScoringError("images", "Provide one inline data URL per image.")
        }
        return url
      }
      vision = (context.model as? MLXVLM.Qwen35)?.config
      if urls.isEmpty {
        guard request.inputParts == nil else {
          throw ScoringError("input_parts", "Provide images for the ordered content parts.")
        }
        parts = []
        maximum = limit ?? Int.max
      } else {
        guard let vision, vision.imageTokenIndex == vision.imageTokenId,
          vision.videoTokenIndex == vision.videoTokenId
        else {
          throw ScoringError("images", "Use a compatible Qwen3.5 vision model for image decisions.")
        }
        let markers = Set([
          vision.visionStartTokenId, vision.visionEndTokenId,
          vision.imageTokenId, vision.videoTokenId,
        ])
        guard markers.count == Self.visionMarkerCount,
          markers.allSatisfy({ (0..<vision.textConfiguration.vocabularySize).contains($0) })
        else {
          throw ScoringError(
            "model", "Check the image and video token IDs in the model configuration.")
        }
        let ordered =
          request.inputParts
          ?? (Array(repeating: JSONValue.null, count: urls.count)
            + (text == "(see image)" ? [] : [.string(text)]))
        guard ordered.count(where: { $0 == .null }) == urls.count else {
          throw ScoringError("input_parts", "Include one image marker per image.")
        }
        parts = try ordered.map { part in
          switch part {
          case .null: return ["type": "image"]
          case .string(let value): return ["type": "text", "text": value]
          default: throw ScoringError("input_parts", "Use text or null for each input part.")
          }
        }
        let texts = parts.compactMap { $0["text"] }
        guard text == (texts.isEmpty ? "(see image)" : texts.joined(separator: "\n\n")) else {
          throw ScoringError("input_parts", "Match the ordered text parts to the decision state.")
        }
        maximum = min(
          limit ?? Int.max,
          vision.textConfiguration.maxPositionEmbeddings,
          DecisionScorer.maxBatchTokens)
      }
      images = try DecisionImages(urls, context: context, limit: maximum)
    }

    func expand(_ tokens: [Int], remaining: Int) throws -> [Int] {
      guard let vision else { return tokens }
      let start = vision.visionStartTokenId
      let pad = vision.imageTokenId
      let end = vision.visionEndTokenId
      let reserved: Set<Int> = [start, pad, end, vision.videoTokenId]
      var count = 0
      var index = 0
      while index < tokens.count {
        if reserved.contains(tokens[index]) {
          guard tokens[index] == start, index <= tokens.count - Self.visionBlockLength,
            tokens[index + 1] == pad, tokens[index + Self.visionBlockLength - 1] == end
          else {
            throw ScoringError(
              "images", "The template must enclose each image in one vision block.")
          }
          count += 1
          index += Self.visionBlockLength
        } else {
          index += 1
        }
      }
      guard count == images.counts.count else {
        throw ScoringError("images", "Match each vision block to exactly one image.")
      }
      guard count > 0 else { return tokens }
      return try images.expand(tokens, imageTokenID: pad, limit: min(maximum, remaining))
    }
  }

  private struct ChatOption {
    let key: String
    let label: String
    let description: String
  }

  private struct ChatQuestion {
    private static let choiceCounts = 2...255
    private static let scoreLevelCounts = 2...10

    let name: String
    let question: Question
    let instructions: String
    let options: [ChatOption]

    init(name: String, question: Question) throws {
      self.name = name
      self.question = question
      guard !name.isEmpty, case .string(let text) = question.instructions, !text.isEmpty else {
        throw ScoringError(
          "instructions", "Provide a name and text instructions for every question.")
      }
      switch question.type {
      case .noul:
        instructions = text
        options = [
          ChatOption(key: "true", label: "Yes", description: "The statement is true."),
          ChatOption(key: "false", label: "No", description: "The statement is false."),
        ]
      case .choice:
        instructions = text
        guard case .object(let choices) = question.criteria,
          Self.choiceCounts.contains(choices.count),
          let order = question.choiceOrder, order.count == choices.count,
          Set(order) == Set(choices.keys)
        else {
          throw ScoringError("choice_order", "List each of the 2 to 255 choices exactly once.")
        }
        options = try order.map { key in
          let description: String
          switch choices[key] {
          case .null: description = ""
          case .string(let value): description = value
          default: throw ScoringError("criteria", "Use text or null for choice descriptions.")
          }
          return ChatOption(key: key, label: key, description: description)
        }
      case .score:
        instructions = text + " Rate along the ordered levels below (lowest first)."
        guard case .array(let levels) = question.criteria,
          Self.scoreLevelCounts.contains(levels.count),
          let labels = question.scoreLabels, labels.count == levels.count,
          let descriptions = question.scoreDescriptions, descriptions.count == levels.count
        else {
          throw ScoringError(
            "criteria", "Provide a label and description for each of 2 to 10 levels.")
        }
        options = labels.indices.map { index in
          ChatOption(key: String(index), label: labels[index], description: descriptions[index])
        }
      }
    }

    func prompt(input: ChatInput, group: [ChatOption], context: ModelContext) throws -> [Int] {
      let lines = zip(DecisionScorer.letters, group).map { letter, option in
        let label = "\(letter). \(option.label)"
        return option.description.isEmpty ? label : "\(label): \(option.description)"
      }
      let questionText =
        "\n\nQuestion: \(instructions)\nOptions:\n" + lines.joined(separator: "\n")
        + "\n\nReply with the letter of the best option only."
      let user: any Sendable
      if input.parts.isEmpty {
        user = input.state + questionText
      } else {
        user = input.parts + [["type": "text", "text": questionText]]
      }
      // Continue the assistant's last message, preserving the template's role and reasoning headers.
      let marker = "CONTINUE_FINAL_MESSAGE_TAG"
      let collision =
        input.state.contains(marker) || questionText.contains(marker)
        || input.parts.contains { $0["text"]?.contains(marker) == true }
      let tag = collision ? UUID().uuidString : marker
      let answer = "Answer:"
      let tokenizer = context.tokenizer
      let complete = try tokenizer.applyChatTemplate(
        messages: [
          ["role": "user", "content": user],
          ["role": "assistant", "content": answer + tag + " "],
        ],
        tools: nil,
        additionalContext: ["enable_thinking": false, "add_generation_prompt": false])
      let rendered = tokenizer.decode(tokenIds: complete, skipSpecialTokens: false)
      guard let end = rendered.range(of: answer + tag, options: .backwards) else {
        throw ScoringError("model", "The chat template cannot continue the assistant answer.")
      }
      let prefix = String(rendered[..<end.lowerBound]) + answer
      return tokenizer.encode(text: prefix, addSpecialTokens: !(context.model is any VLMModel))
    }

    func answer(_ probabilities: [Double]) -> JSONValue {
      if probabilities.isEmpty { return .object(["type": .string("refusal")]) }
      if question.type == .noul {
        return .object(["type": .string("noul"), "noul": .double(probabilities[0])])
      }
      return DecisionScorer.letterAnswer(
        type: question.type,
        keys: options.map(\.key),
        criteria: question.criteria,
        probabilities: probabilities
      )
    }
  }

  private static func letterIDs(_ tokenizer: any Tokenizer) throws -> [[Int]] {
    var claimed = Set<Int>()
    return try letters.map { letter in
      var ids: [Int] = []
      for spelling in [String(letter), " \(letter)"] {
        let encoded = tokenizer.encode(text: spelling, addSpecialTokens: false)
        if encoded.count == 1, !ids.contains(encoded[0]) { ids.append(encoded[0]) }
      }
      guard !ids.isEmpty, claimed.isDisjoint(with: ids) else {
        throw ScoringError(
          "model", "The tokenizer needs distinct single-token spellings for A through Z.")
      }
      claimed.formUnion(ids)
      return ids
    }
  }

  private func chatProbabilities(
    tokens: [Int],
    spellings: ArraySlice<[Int]>,
    requireAnswer: Bool,
    model: any LanguageModel,
    image: LMInput.ProcessedImage?
  ) throws -> [Double] {
    let logits = try promptLogits(
      tokens: tokens, model: model, cache: scoringCache(model), image: image)
    let ids = Array(spellings.joined())
    let values = try Self.letterLogProbabilities(logits, ids: ids)
    var offset = 0
    let scores = spellings.map { variants -> Double in
      defer { offset += variants.count }
      let first = values[offset]
      guard variants.count == Self.maxSpellings else { return first }
      let second = values[offset + 1]
      if first == -.infinity { return second }
      if second == -.infinity { return first }
      return max(first, second) + log1p(exp(-abs(first - second)))
    }
    guard !scores.contains(where: \.isNaN) else { return [] }
    return Self.probabilities(scores, minimumMass: requireAnswer ? Self.minimumAnswerMass : nil)
  }

  func chatDecisions(_ request: SystemRequest, context: ModelContext) throws -> Fields {
    guard let order = request.questionOrder, Self.chatQuestionCounts.contains(order.count),
      order.count == request.questions.count, Set(order) == Set(request.questions.keys)
    else {
      throw ScoringError("question_order", "List each requested question once, in input order.")
    }
    let questions = try order.map { name in
      guard let question = request.questions[name] else {
        throw ScoringError("questions", "Missing question in the decision request.")
      }
      return try ChatQuestion(name: name, question: question)
    }
    let input = try ChatInput(request, context: context, limit: limit)
    let spellings = try Self.letterIDs(context.tokenizer)
    var inputCount = 0
    var answers: Fields = [:]
    for question in questions {
      func read(_ options: [ChatOption], requireAnswer: Bool) throws -> [Double] {
        try Task.checkCancellation()
        let prompt = try question.prompt(input: input, group: options, context: context)
        let tokens = try input.expand(prompt, remaining: DecisionScorer.maxBatchTokens - inputCount)
        inputCount += tokens.count
        guard !tokens.isEmpty, tokens.count <= (limit ?? Int.max),
          inputCount <= DecisionScorer.maxBatchTokens
        else {
          throw ScoringError(
            "state", "The decision prompts exceed the context or batch token limit.")
        }
        return try chatProbabilities(
          tokens: tokens,
          spellings: spellings.prefix(options.count),
          requireAnswer: requireAnswer,
          model: context.model,
          image: input.images.processed)
      }
      let groups = Self.optionGroups(question.options, width: spellings.count)
      // The model may reject a whole group. Only the final answer needs half the probability mass.
      let parts = try groups.map { try read($0, requireAnswer: groups.count == 1) }
      let probabilities: [Double]
      if parts.contains(where: \.isEmpty) {
        probabilities = []
      } else if groups.count == 1 {
        probabilities = parts[0]
      } else {
        let winners = zip(groups, parts).map { $0.0[Self.winner($0.1)] }
        let final = try read(winners, requireAnswer: true)
        probabilities = final.isEmpty ? [] : Self.compose(parts, winners: final)
      }
      answers[question.name] = question.answer(probabilities)
    }
    return [
      "model": .string(request.model), "answers": .object(answers),
      "usage": .object(["input_tokens": .int(inputCount), "output_tokens": .int(0)]),
    ]
  }
}
