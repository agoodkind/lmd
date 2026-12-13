//
//  AnthropicMessages+Response.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "AnthropicResponse")

extension AnthropicMessages {
  struct Completion: Decodable {
    let id: String?
    let choices: [Choice]?
    let usage: Usage?
    let timings: Fields?
    let promptProgress: PromptProgress?
    let error: Failure?
    let inputTokens: Int?

    struct Failure: Decodable {
      let message: String
    }

    struct Choice: Decodable {
      let message: Output?
      let delta: Output?
      let finishReason: String?
      let stopSequence: String?
    }

    struct Output: Decodable {
      let content: String?
      let reasoningContent: String?
      let toolCalls: [Call]?
    }

    struct Call: Decodable {
      let index: Int?
      let id: String?
      let function: Function?
    }

    struct Function: Decodable {
      let name: String?
      let arguments: String?
    }

    struct PromptProgress: Decodable {
      let total: Int
      let cache: Int
      let processed: Int
      let timeMs: Double

      var value: JSONValue {
        .object([
          "total": .int(total), "cache": .int(cache), "processed": .int(processed),
          "time_ms": .double(timeMs),
        ])
      }
    }

    private enum PromptKey: String, CodingKey {
      case cachedTokens
      case lostState
      case prefixTokens
      case reuseEnd
      case reuseEndTokens
      case stateSource
    }

    struct PromptDetails: Decodable {
      let cachedTokens: Int?
      let diagnostics: Fields

      init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: PromptKey.self)
        cachedTokens = try fields.decodeIfPresent(Int.self, forKey: .cachedTokens)
        var values: Fields = [:]
        values["prefix_tokens"] = try fields.decodeIfPresent(Int.self, forKey: .prefixTokens)
          .map(JSONValue.int)
        // A null source reports a cache miss. Older hosts omit this field entirely.
        if fields.contains(.stateSource) {
          let source = try fields.decodeIfPresent(String.self, forKey: .stateSource)
          values["state_source"] = source.map(JSONValue.string) ?? .null
        }
        values["lost_state"] = try fields.decodeIfPresent(Bool.self, forKey: .lostState)
          .map(JSONValue.bool)
        values["reuse_end"] = try fields.decodeIfPresent(String.self, forKey: .reuseEnd)
          .map(JSONValue.string)
        values["reuse_end_tokens"] = try fields.decodeIfPresent(Int.self, forKey: .reuseEndTokens)
          .map(JSONValue.int)
        diagnostics = values
      }
    }

    struct CompletionDetails: Decodable {
      let reasoningTokens: Int?
    }

    struct Usage: Decodable {
      let promptTokens: Int
      let promptTokensDetails: PromptDetails?
      let completionTokens: Int
      let completionTokensDetails: CompletionDetails?

      var value: JSONValue {
        var counts = promptTokensDetails?.diagnostics ?? [:]
        counts["input_tokens"] = .int(promptTokens)
        counts["output_tokens"] = .int(completionTokens)
        if let cached = promptTokensDetails?.cachedTokens {
          counts["cache_read_input_tokens"] = .int(cached)
          counts["input_tokens"] = .int(promptTokens - cached)
        }
        if let tokens = completionTokensDetails?.reasoningTokens {
          counts["output_tokens_details"] = .object(["thinking_tokens": .int(tokens)])
        }
        return .object(counts)
      }
    }

    static func decode(_ body: Data) throws -> Self {
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let chunk = try decoder.decode(Self.self, from: body)
      if let counts = chunk.usage, let cached = counts.promptTokensDetails?.cachedTokens,
        cached < 0 || cached > counts.promptTokens
      {
        throw Invalid("Cached tokens must fit within the prompt token count.")
      }
      return chunk
    }
  }

  static func stopFields(_ reason: String, sequence: String?) throws -> Fields {
    if reason == "stop", let sequence, !sequence.isEmpty {
      return ["stop_reason": .string("stop_sequence"), "stop_sequence": .string(sequence)]
    }
    let label: String
    switch reason {
    case "stop": label = "end_turn"
    case "length": label = "max_tokens"
    case "tool_calls": label = "tool_use"
    case "content_filter": label = "refusal"
    default: throw Invalid("The backend returned an unsupported finish reason.")
    }
    return ["stop_reason": .string(label), "stop_sequence": .null]
  }

  static func message(id: String, model: String, usage: Completion.Usage?) -> Fields {
    [
      "type": .string("message"), "id": .string(id), "model": .string(model),
      "role": .string("assistant"), "content": .array([]),
      "stop_reason": .null, "stop_sequence": .null,
      "usage": usage?.value ?? .object(["input_tokens": .int(0), "output_tokens": .int(0)]),
    ]
  }

  static func toolBlock(id: String, name: String, arguments: String) throws -> JSONValue {
    let input = try JSONDecoder().decode(Fields.self, from: Data(arguments.utf8))
    return .object([
      "type": .string("tool_use"), "id": .string(id), "name": .string(name),
      "input": .object(input),
    ])
  }

  static func thinkingBlock(_ value: String, signature: String = "") -> JSONValue {
    .object([
      "type": .string("thinking"), "thinking": .string(value), "signature": .string(signature),
    ])
  }

  static let badGateway = 502
  private static let success = 200..<300

  public static func response(_ result: BackendChatResult, model: String) -> BackendChatResult {
    response(result, model: model, encryption: nil)
  }

  static func response(
    _ result: BackendChatResult, model: String, encryption: ResponseReasoning?
  ) -> BackendChatResult {
    switch result {
    case let .buffered(status, _, body):
      do {
        let completion = try Completion.decode(body)
        guard success.contains(status), completion.error == nil else {
          return error(
            statusCode: success.contains(status) ? badGateway : status,
            message: completion.error?.message ?? "The chat backend rejected the request."
          )
        }
        if let count = completion.inputTokens {
          return try json(status: status, fields: ["input_tokens": .int(count)])
        }
        return try buffered(completion, model: model, status: status, encryption: encryption)
      } catch {
        log.error("messages.response_invalid status=\(status, privacy: .public)")
        return Self.error(
          statusCode: success.contains(status) ? badGateway : status,
          message: "The chat backend did not return a valid response."
        )
      }
    case let .streaming(status, _, events, _, lifetime):
      guard success.contains(status) else {
        return error(statusCode: status, message: "The chat backend rejected the stream.")
      }
      return .streaming(
        statusCode: status,
        contentType: "text/event-stream",
        events: AnthropicStream.convert(events, model: model, encryption: encryption),
        appendDoneFrame: false,
        lifetimeToken: lifetime
      )
    }
  }

  private static func buffered(
    _ completion: Completion, model: String, status: Int, encryption: ResponseReasoning?
  ) throws -> BackendChatResult {
    guard let choice = completion.choices?.first, let output = choice.message,
      let reason = choice.finishReason, let id = completion.id, let usage = completion.usage
    else { throw Invalid("The backend response lacks a complete message.") }
    var blocks: [JSONValue] = []
    if let thinking = output.reasoningContent, !thinking.isEmpty {
      if let encryption {
        blocks.append(try thinkingBlock("", signature: encryption.seal(thinking, id: id)))
      } else {
        blocks.append(thinkingBlock(thinking))
      }
    }
    if let text = output.content, !text.isEmpty {
      blocks.append(.object(["type": .string("text"), "text": .string(text)]))
    }
    for call in output.toolCalls ?? [] {
      guard let callID = call.id, let name = call.function?.name,
        let arguments = call.function?.arguments
      else { throw Invalid("The backend returned an incomplete tool call.") }
      blocks.append(try toolBlock(id: callID, name: name, arguments: arguments))
    }
    var fields = message(id: id, model: model, usage: usage)
    fields["content"] = .array(blocks)
    fields["timings"] = completion.timings.map(JSONValue.object)
    fields.merge(try stopFields(reason, sequence: choice.stopSequence)) { _, final in final }
    return try json(status: status, fields: fields)
  }

  private static func json(status: Int, fields: Fields) throws -> BackendChatResult {
    .buffered(
      statusCode: status,
      contentType: "application/json",
      body: try JSONEncoder().encode(fields)
    )
  }

  static func failure(type: String, message: String) -> Fields {
    [
      "type": .string("error"),
      "error": .object(["type": .string(type), "message": .string(message)]),
    ]
  }

  public static func error(statusCode: Int, message: String) -> BackendChatResult {
    let unauthorized = 401
    let forbidden = 403
    let notFound = 404
    let tooLarge = 413
    let rateLimit = 429
    let overloaded = 529
    let types: [Int: String] = [
      unauthorized: "authentication_error", forbidden: "permission_error",
      notFound: "not_found_error", tooLarge: "request_too_large",
      rateLimit: "rate_limit_error", overloaded: "overloaded_error",
    ]
    let serverError = 500
    let type =
      types[statusCode] ?? (statusCode >= serverError ? "api_error" : "invalid_request_error")
    do {
      return try json(status: statusCode, fields: failure(type: type, message: message))
    } catch {
      log.fault("messages.error_encoding_failed")
      let body =
        #"{"type":"error","error":{"type":"api_error","message":"Cannot encode the error."}}"#
      return .buffered(
        statusCode: serverError, contentType: "application/json", body: Data(body.utf8))
    }
  }
}
