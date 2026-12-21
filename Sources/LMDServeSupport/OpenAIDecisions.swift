//
//  OpenAIDecisions.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "OpenAIDecisions")

public struct OpenAIDecisions: Sendable {
  private typealias Fields = [String: JSONValue]
  private typealias Invalid = AnthropicMessages.Invalid

  private struct Request: Decodable {
    let model: String
    let input: JSONValue
    let questions: [Question]
  }

  private struct Question: Decodable {
    let name: String
    let instructions: String
    let type: String
    let choices: [JSONValue]?
    let levels: [JSONValue]?
  }

  private struct Option {
    let key: String
    let value: JSONValue
    let description: JSONValue
    let detail: String

    init(_ item: JSONValue, index: Int, score: Bool) throws {
      let fields: Fields
      let field = score ? "label" : "value"
      if case .object(let object) = item {
        fields = object
      } else {
        fields = [field: item]
      }
      guard let raw = fields[field] else { throw Invalid("Provide \(field) for each option.") }
      let label: String
      switch raw {
      case .bool(let flag) where !score: label = String(flag)
      case .string(let text): label = text
      default: throw Invalid("Use text for levels and text or booleans for choices.")
      }
      key = score ? String(index) : label
      value = raw
      switch fields["description"] ?? .null {
      case .null:
        detail = ""
        description = score ? .string(label) : .null
      case .string(let text):
        detail = text
        if score {
          description = .string(text.isEmpty ? label : "\(label): \(text)")
        } else {
          description = .string(text)
        }
      default: throw Invalid("Use text or null for each description.")
      }
    }
  }

  private struct Prepared {
    let name: String
    let type: String
    let options: [Option]

    init(_ question: Question) throws {
      name = question.name
      type = question.type
      guard !name.isEmpty, !question.instructions.isEmpty else {
        throw Invalid("Provide a name and instructions for each question.")
      }
      let minimumOptions = 2
      switch type {
      case "predicate": options = []
      case "choice":
        let limit = 255
        guard let choices = question.choices, (minimumOptions...limit).contains(choices.count)
        else {
          throw Invalid("Provide 2 to 255 choices.")
        }
        options = try choices.enumerated().map { try Option($1, index: $0, score: false) }
        guard Set(options.map(\.key)).count == options.count else {
          throw Invalid("Use unique choice values.")
        }
      case "score":
        let limit = 10
        guard let levels = question.levels, (minimumOptions...limit).contains(levels.count) else {
          throw Invalid("Provide 2 to 10 ordered levels.")
        }
        options = try levels.enumerated().map { try Option($1, index: $0, score: true) }
      default: throw Invalid("Use predicate, choice or score for each question type.")
      }
    }

    func systemQuestion(_ instructions: String) -> JSONValue {
      var fields: Fields = [
        "instructions": .string(instructions), "type": .string(type == "predicate" ? "noul" : type),
      ]
      if type == "choice" {
        let pairs = options.map { ($0.key, $0.description) }
        fields["criteria"] = .object(Dictionary(uniqueKeysWithValues: pairs))
        fields["choice_order"] = .array(options.map { .string($0.key) })
      } else if type == "score" {
        fields["criteria"] = .array(options.map(\.description))
        fields["score_labels"] = .array(options.map(\.value))
        fields["score_descriptions"] = .array(options.map { .string($0.detail) })
      }
      return .object(fields)
    }
  }

  public let systemBody: Data
  private let model: String
  private let questions: [Prepared]

  public init(_ data: Data) throws {
    let request = try JSONDecoder().decode(Request.self, from: data)
    let limit = 64
    guard !request.model.isEmpty else { throw Invalid("Provide a model.") }
    guard (1...limit).contains(request.questions.count) else {
      throw Invalid("SwiftLM accepts 1 to 64 questions per request.")
    }
    model = request.model
    questions = try request.questions.map(Prepared.init)
    var fields: Fields = [:]
    for (question, original) in zip(questions, request.questions) {
      guard fields[question.name] == nil else { throw Invalid("Use unique question names.") }
      fields[question.name] = question.systemQuestion(original.instructions)
    }
    var body: Fields = [
      "model": .string(model),
      "questions": .object(fields),
      "question_order": .array(questions.map { .string($0.name) }),
      "decisions_api": .bool(true),
    ]
    try Input(request.input).add(to: &body)
    systemBody = try JSONEncoder().encode(body)
    log.debug("decisions.prepared questions=\(fields.count, privacy: .public)")
  }

  private struct Input {
    private var texts: [String] = []
    private var parts: [JSONValue] = []
    private var images: [JSONValue] = []
    private var audio: String?

    init(_ input: JSONValue) throws {
      if case .string(let text) = input {
        append(text)
        return
      }
      guard case .array(let messages) = input, !messages.isEmpty else {
        throw Invalid("Provide input text or user messages.")
      }
      for message in messages {
        guard case .object(let fields) = message,
          fields["role"] == nil || fields["role"] == .string("user")
        else { throw Invalid("Use user messages for decision input.") }
        switch fields["content"] {
        case .string(let text): append(text)
        case .array(let content) where !content.isEmpty:
          for part in content { try append(part) }
        default: throw Invalid("Provide text, images, or audio for each user message.")
        }
      }
    }

    private mutating func append(_ text: String) {
      texts.append(text)
      parts.append(.string(text))
    }

    private mutating func append(_ part: JSONValue) throws {
      guard case .object(let fields) = part else {
        throw Invalid("Provide an input_text, input_image, or input_audio object.")
      }
      switch fields["type"] {
      case .string("input_text"):
        guard case .string(let text) = fields["text"] else {
          throw Invalid("Provide text for each input_text part.")
        }
        append(text)
      case .string("input_image"):
        guard audio == nil else {
          throw Invalid("Use either images or audio in a decision request.")
        }
        guard case .string(let url) = fields["image_url"], url.hasPrefix("data:image/"),
          let comma = url.firstIndex(of: ","), url[..<comma].hasSuffix(";base64"),
          url.index(after: comma) < url.endIndex
        else { throw Invalid("Provide a base64 image data URL for each input_image part.") }
        images.append(.string(url))
        parts.append(.null)
      case .string("input_audio"):
        try appendAudio(fields["input_audio"])
      default: throw Invalid("Use input_text, input_image, or input_audio parts for decisions.")
      }
    }

    private mutating func appendAudio(_ input: JSONValue?) throws {
      guard audio == nil, images.isEmpty else {
        throw Invalid("Provide one audio clip without images.")
      }
      guard case .object(let fields) = input, case .string(let data) = fields["data"],
        !data.isEmpty
      else { throw Invalid("Provide base64 data for input_audio.") }
      let mime: String
      switch fields["format"] {
      case .string("wav"): mime = "audio/wav"
      case .string("mp3"): mime = "audio/mpeg"
      case .string("flac"): mime = "audio/flac"
      case .string("m4a"): mime = "audio/mp4"
      default: throw Invalid("Use WAV, MP3, FLAC, or M4A audio for decisions.")
      }
      audio = "data:\(mime);base64,\(data)"
    }

    func add(to body: inout Fields) {
      if let audio {
        body["audio"] = .string(audio)
        if !texts.isEmpty { body["state"] = .string(texts.joined(separator: "\n\n")) }
        return
      }
      let state = texts.isEmpty ? "(see image)" : texts.joined(separator: "\n\n")
      body["state"] = .string(state)
      guard !images.isEmpty else { return }
      body["images"] = .array(images)
      // Chat models need the original order. Each null marks the next image.
      body["input_parts"] = .array(parts)
    }
  }

  public static func invalid(_ error: Error) -> BackendChatResult {
    let badRequest = 400
    return backendErrorResult(
      statusCode: badRequest,
      message: (error as? Invalid)?.localizedDescription ?? "Invalid decision request.",
      type: "invalid_request_error")
  }
}

// MARK: - OpenAIDecisions

extension OpenAIDecisions {
  private struct Reply: Decodable {
    struct Answer: Decodable {
      let type: String
      let noul: Double?
      let confidence: Double?
      let choice: String?
      let probabilities: [String: Double]?
    }

    enum Readout: String, Decodable {
      case clef
      case d1
      case d3 = "d3-code-readout-v1"
    }

    let readout: Readout?
    let answers: [String: Answer]
    let usage: [String: Int]
  }

  private enum Failure: Error {
    case invalidReply
  }

  public func response(_ result: BackendChatResult) -> BackendChatResult {
    let ok = 200
    let badGateway = 502
    do {
      guard case let .buffered(status, _, body) = result else { throw Failure.invalidReply }
      guard status == ok else { return result }
      let reply = try JSONDecoder().decode(Reply.self, from: body)
      guard let tokens = reply.usage["input_tokens"], tokens >= 0, reply.usage["output_tokens"] == 0
      else { throw Failure.invalidReply }
      let answers = try questions.map { question in
        try Self.answer(question, reply.answers[question.name], readout: reply.readout)
      }
      let fields: Fields = [
        "object": .string("decision"), "model": .string(model), "answers": .array(answers),
        "usage": .object(["input_tokens": .int(tokens), "output_tokens": .int(0)]),
      ]
      return .buffered(
        statusCode: ok, contentType: "application/json", body: try JSONEncoder().encode(fields))
    } catch {
      return backendErrorResult(
        statusCode: badGateway,
        message: "SwiftLM returned invalid decision scores.",
        type: "server_error")
    }
  }

  private static func rounded(_ value: Double) -> JSONValue {
    let scale = 10_000.0
    return .double((value * scale).rounded(.toNearestOrEven) / scale)
  }

  private static func answer(
    _ question: Prepared, _ reply: Reply.Answer?, readout: Reply.Readout?
  ) throws -> JSONValue {
    if reply?.type == "refusal", readout == nil {
      return .object(["name": .string(question.name), "type": .string("refusal")])
    }
    var fields: Fields = ["name": .string(question.name), "type": .string(question.type)]
    if question.type == "predicate" {
      guard reply?.type == "noul", let probability = reply?.noul, (0...1).contains(probability)
      else { throw Failure.invalidReply }
      fields["probability"] = rounded(probability)
      return .object(fields)
    }
    guard reply?.type == question.type, let distribution = reply?.probabilities,
      distribution.count == question.options.count
    else { throw Failure.invalidReply }
    let weights = try question.options.map { option in
      guard let value = distribution[option.key], (0...1).contains(value) else {
        throw Failure.invalidReply
      }
      return value
    }
    let tolerance = 1e-6
    guard abs(weights.reduce(0, +) - 1) < tolerance,
      let best = weights.indices.max(by: { weights[$0] < weights[$1] })
    else { throw Failure.invalidReply }
    let score = question.type == "score"
    let rows: [JSONValue] = weights.indices.map { index in
      let value = question.options[index].value
      var row: Fields = [
        "value": score ? .int(index) : value, "probability": rounded(weights[index]),
      ]
      if score { row["label"] = value }
      return .object(row)
    }
    fields["probabilities"] = .array(rows)
    let count = Double(weights.count)
    if score {
      var expected = 0.0
      var spread = 0.0
      var uniform = 0.0
      let half = 0.5
      let midpoint = (count - 1) * half
      for index in weights.indices {
        expected += Double(index) * weights[index]
        spread += Double(abs(index - best)) * weights[index]
        uniform += abs(Double(index) - midpoint) / count
      }
      fields["score"] = rounded(expected)
      fields["confidence"] = rounded(max(0, 1 - spread / uniform))
    } else {
      fields["choice"] = question.options[best].value
      fields["confidence"] = rounded(max(0, (weights[best] * count - 1) / (count - 1)))
    }
    if readout != nil {
      try applyReadout(reply, to: &fields, distribution: distribution)
    }
    return .object(fields)
  }

  private static func applyReadout(
    _ reply: Reply.Answer?,
    to fields: inout Fields,
    distribution: [String: Double]
  ) throws {
    guard let confidence = reply?.confidence, (0...1).contains(confidence) else {
      throw Failure.invalidReply
    }
    fields["confidence"] = rounded(confidence)
    guard reply?.type == "choice", let winner = reply?.choice else { return }
    // Clef sorts option spans by key. Resolve tied scores in the caller's original choice order.
    guard distribution[winner] == distribution.values.max() else { throw Failure.invalidReply }
  }
}
