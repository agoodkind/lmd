//
//  AnthropicMessages.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "AnthropicMessages")

public enum AnthropicMessages {
  typealias Fields = [String: JSONValue]

  public struct Prepared: Sendable {
    public let chatBody: Data
    let model: String
    let encryption: ResponseReasoning?

    public func response(_ result: BackendChatResult) -> BackendChatResult {
      AnthropicMessages.response(result, model: model, encryption: encryption)
    }
  }

  struct Invalid: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  private struct Envelope: Decodable {
    let request: Request
    let sampling: Fields

    init(from decoder: Decoder) throws {
      request = try Request(from: decoder)
      sampling = try AdapterSampling.messageFields(from: decoder)
    }
  }

  private struct Request: Decodable {
    let model: String
    let messages: [Turn]
    let system: JSONValue?
    let maxTokens: Int?
    let tools: [Tool]?
    let toolChoice: Fields?
    let thinking: Fields?
    let outputConfig: Fields?
    let outputFormat: JSONValue?
    let chatTemplateKwargs: Fields?
    let enableThinking: JSONValue?
    let thinkingBudget: Int?
    let thinkingTokenBudget: Int?
    let preserveThinking: JSONValue?
    let contextManagement: Fields?
    let cacheSalt: String?
    let priority: JSONValue?
    let timeout: JSONValue?
  }

  private struct Turn: Decodable {
    let role: String
    let content: JSONValue

    func translated(cipher: ResponseReasoning) throws -> [JSONValue] {
      guard role == "user" || role == "assistant" else {
        throw Invalid("Use user, assistant or system messages.")
      }
      guard case .array(let blocks) = content else {
        return [.object(["role": .string(role), "content": .string(try text(content))])]
      }
      guard !blocks.isEmpty else { throw Invalid("Provide at least one content block.") }

      var messages: [JSONValue] = []
      var calls: [JSONValue] = []
      var parts: [JSONValue] = []
      for block in blocks {
        guard case .object(let fields) = block else { throw Invalid("Provide content blocks.") }
        switch fields["type"] {
        case .string("text"):
          guard case .string(let value) = fields["text"] else {
            throw Invalid("Provide a text field in each text block.")
          }
          parts.append(.object(["type": .string("text"), "text": .string(value)]))
        case .string("image") where role == "user":
          parts.append(try image(fields))
        case .string("document"):
          parts.append(try document(fields))
        case .string("thinking") where role == "assistant":
          let value = try replayThinking(fields, cipher: cipher)
          let tagged = "<think>\n\(value)\n</think>\n"
          parts.append(.object(["type": .string("text"), "text": .string(tagged)]))
        case .string("redacted_thinking") where role == "assistant":
          try validateRedaction(fields)
        case .string("tool_use") where role == "assistant":
          calls.append(try toolCall(fields))
        case .string("tool_result") where role == "user" && parts.isEmpty:
          messages.append(try toolResult(fields))
        default:
          throw Invalid("Unsupported content block or role. Place tool results before user text.")
        }
      }
      if role == "assistant" || !parts.isEmpty {
        var message: Fields = ["role": .string(role)]
        if parts.isEmpty, calls.isEmpty { message["content"] = .string("") }
        if !parts.isEmpty { message["content"] = .array(parts) }
        if !calls.isEmpty { message["tool_calls"] = .array(calls) }
        messages.append(.object(message))
      }
      return messages
    }

    // The provider encrypts this content. Omit it from the model prompt.
    private func validateRedaction(_ fields: Fields) throws {
      guard case .string(let data) = fields["data"], !data.isEmpty else {
        throw Invalid("Provide nonempty string data for redacted_thinking.")
      }
    }

    private func image(_ fields: Fields) throws -> JSONValue {
      guard case .object(let source) = fields["source"], source["type"] == .string("base64"),
        case .string(let mime) = source["media_type"], mime.hasPrefix("image/"),
        case .string(let bytes) = source["data"], Data(base64Encoded: bytes) != nil
      else { throw Invalid("Provide a base64 image with an image media type.") }
      let url = JSONValue.string("data:\(mime);base64,\(bytes)")
      return .object(["type": .string("image_url"), "image_url": .object(["url": url])])
    }

    private func document(_ fields: Fields) throws -> JSONValue {
      guard role == "user" else { throw Invalid("Use PDF documents only in user messages.") }
      guard fields.keys.allSatisfy({ ["type", "source", "title", "cache_control"].contains($0) }),
        case .object(let source) = fields["source"],
        source.keys.allSatisfy({ ["type", "media_type", "data"].contains($0) })
      else {
        throw Invalid("Provide a PDF source without file IDs, URLs, citations or passwords.")
      }
      guard source["type"] == .string("base64"), source["media_type"] == .string("application/pdf"),
        case .string(let bytes) = source["data"], !bytes.isEmpty, !bytes.contains(":")
      else { throw Invalid("Provide base64 document data with media_type application/pdf.") }
      let url = JSONValue.string("data:application/pdf;base64,\(bytes)")
      return .object(["type": .string("file"), "file": .object(["file_data": url])])
    }

    private func toolCall(_ fields: Fields) throws -> JSONValue {
      guard case .string(let id) = fields["id"], case .string(let name) = fields["name"],
        case .object(let arguments) = fields["input"]
      else { throw Invalid("Provide a tool_use id, name and input object.") }
      let data = try JSONEncoder().encode(arguments)
      guard let encoded = String(data: data, encoding: .utf8) else {
        throw Invalid("Cannot encode tool arguments as UTF-8.")
      }
      return .object([
        "id": .string(id), "type": .string("function"),
        "function": .object([
          "name": .string(name), "arguments": .string(encoded),
        ]),
      ])
    }

    private func toolResult(_ fields: Fields) throws -> JSONValue {
      guard case .string(let id) = fields["tool_use_id"], let result = fields["content"] else {
        throw Invalid("Provide tool_use_id and content for each tool_result.")
      }
      let prefix = fields["is_error"] == .bool(true) ? "Tool error: " : ""
      return .object([
        "role": .string("tool"), "tool_call_id": .string(id),
        "content": .string(prefix + (try text(result, toolResult: true))),
      ])
    }
  }

}

// MARK: - AnthropicMessages

extension AnthropicMessages {
  public static func chatBody(_ data: Data, countOnly: Bool) throws -> Data {
    let prepared = try prepare(
      data, countOnly: countOnly, reasoningKey: ResponseReasoning.ephemeralKey())
    guard prepared.encryption == nil else {
      throw Invalid("Use AnthropicMessages.prepare with a reasoning key for hidden thinking.")
    }
    return prepared.chatBody
  }

  @preconcurrency
  public static func prepare(
    _ data: Data,
    countOnly: Bool,
    reasoningKey: @escaping @Sendable () throws -> SymmetricKey
  ) throws -> Prepared {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let envelope: Envelope
    do {
      envelope = try decoder.decode(Envelope.self, from: data)
    } catch {
      throw Invalid("Provide a Messages request with a model and a messages array.")
    }
    let request = envelope.request
    guard !request.model.isEmpty, !request.messages.isEmpty else {
      throw Invalid("Provide a model and at least one message.")
    }
    let cipher = ResponseReasoning(model: request.model, key: reasoningKey, purpose: .messages)
    var messages: [JSONValue] = []
    var available = ToolSet(tools: request.tools ?? [])
    if let system = request.system,
      let value = try available.systemText(system, allowChanges: false)
    {
      messages.append(.object(["role": .string("system"), "content": .string(value)]))
    }
    for turn in request.messages {
      if turn.role == "system" {
        if let value = try available.systemText(turn.content, allowChanges: true) {
          messages.append(.object(["role": .string("system"), "content": .string(value)]))
        }
      } else {
        try available.observe(role: turn.role, content: turn.content)
        messages.append(contentsOf: try turn.translated(cipher: cipher))
      }
    }

    var body: Fields = ["model": .string(request.model), "messages": .array(messages)]
    if request.tools != nil || available.changed {
      body["tools"] = .array(available.definitions)
    }
    try applyToolChoice(request, to: &body)
    body["cache_salt"] = request.cacheSalt.map(JSONValue.string)
    body["priority"] = request.priority
    body["timeout"] = request.timeout
    let hidden = try applyThinking(request, to: &body)
    try applyFormat(request, to: &body)
    try AdapterSampling.apply(envelope.sampling, to: &body, messages: true, countOnly: countOnly)
    if !countOnly {
      guard let limit = request.maxTokens, limit > 0 else {
        throw Invalid("Provide a positive max_tokens value.")
      }
      body["max_tokens"] = .int(limit)
    }
    log.debug("messages.request_converted count_only=\(countOnly, privacy: .public)")
    return Prepared(
      chatBody: try JSONEncoder().encode(body),
      model: request.model,
      encryption: hidden && !countOnly ? cipher : nil)
  }

  private static func applyToolChoice(_ request: Request, to body: inout Fields) throws {
    if let disable = request.toolChoice?["disable_parallel_tool_use"] {
      guard case .bool(let value) = disable else {
        throw Invalid("Use a boolean for disable_parallel_tool_use.")
      }
      body["parallel_tool_calls"] = .bool(!value)
    }
    switch request.toolChoice?["type"] {
    case nil where request.toolChoice == nil, .string("auto"):
      return
    case .string("any"):
      body["tool_choice"] = .string("required")
    case .string("tool"):
      guard case .string(let name) = request.toolChoice?["name"], !name.isEmpty else {
        throw Invalid("Specify a tool name.")
      }
      body["tool_choice"] = .object([
        "type": .string("function"), "function": .object(["name": .string(name)]),
      ])
    case .string("none"):
      body["tools"] = nil
      body["tool_choice"] = .string("none")
    default:
      throw Invalid("Use auto, any, tool or none for tool_choice.type.")
    }
  }

}

// MARK: - AnthropicMessages

extension AnthropicMessages {
  private static func applyFormat(_ request: Request, to body: inout Fields) throws {
    let format = request.outputConfig?["format"]
    guard format == nil || request.outputFormat == nil else {
      throw Invalid("Choose either output_config.format or output_format.")
    }
    guard let value = format ?? request.outputFormat else { return }
    guard body["enable_thinking"] == .bool(false) else {
      throw Invalid("SwiftLM cannot combine guided JSON and thinking.")
    }
    guard case .object(var fields) = value,
      fields.removeValue(forKey: "type") == .string("json_schema"),
      case .object = fields["schema"],
      fields.keys.allSatisfy({ ["schema", "name"].contains($0) })
    else { throw Invalid("Provide a json_schema format with a schema object.") }
    guard case .string(let name) = fields["name"] ?? .string("response"), !name.isEmpty else {
      throw Invalid("Provide a nonempty schema name.")
    }
    fields["name"] = .string(name)
    body["response_format"] = .object([
      "type": .string("json_schema"), "json_schema": .object(fields),
    ])
  }

  private static func preservation(_ request: Request) throws -> JSONValue? {
    guard let context = request.contextManagement else { return request.preserveThinking }
    guard case .array(let edits) = context["edits"] else {
      throw Invalid("Provide context_management.edits as an array.")
    }
    for value in edits {
      guard case .object(let edit) = value, edit["type"] == .string("clear_thinking_20251015"),
        edit["keep"] == .string("all")
      else { throw Invalid("Use clear_thinking_20251015 with keep set to all.") }
    }
    guard !edits.isEmpty else { return request.preserveThinking }
    guard request.preserveThinking == nil || request.preserveThinking == .bool(true) else {
      throw Invalid("Keeping all thinking requires preserve_thinking.")
    }
    return .bool(true)
  }

  private static func applyThinking(_ request: Request, to body: inout Fields) throws -> Bool {
    let config = request.outputConfig ?? [:]
    guard config.keys.allSatisfy({ ["effort", "format"].contains($0) }) else {
      throw Invalid("SwiftLM cannot apply these output_config options.")
    }
    let thinking = request.thinking ?? ["type": .string("disabled")]
    let (active, budget) = try thinkingMode(thinking)
    let options = try ThinkingOptions(
      template: request.chatTemplateKwargs,
      explicit: request.enableThinking,
      budgets: [budget, request.thinkingBudget, request.thinkingTokenBudget],
      effort: config["effort"],
      preserve: preservation(request))
    if request.thinking != nil, options.override == nil, let effort = options.effort,
      effort.enabled != active
    {
      throw Invalid("The reasoning effort conflicts with thinking.type.")
    }
    let enabled = active || (request.thinking == nil && options.budget != nil)
    try options.apply(to: &body, enabled: .bool(enabled))
    if active, options.effort == nil, body["enable_thinking"] == .bool(true) {
      body["reasoning_effort"] = .string(ReasoningEffort.high.rawValue)
    }
    return thinking["display"] == .string("omitted") || thinking["display"] == .string("updates")
  }

  private static func thinkingMode(_ thinking: Fields) throws -> (enabled: Bool, budget: Int?) {
    guard thinking.keys.allSatisfy({ ["type", "budget_tokens", "display"].contains($0) }),
      case .string(let display) = thinking["display"] ?? .string("summarized"),
      ["summarized", "omitted", "updates"].contains(display)
    else { throw Invalid("Use type, budget_tokens and a summarized, omitted or updates display.") }
    switch thinking["type"] {
    case .string("disabled"), .string("off"), .string("none"):
      guard thinking.count == 1 else {
        throw Invalid("Disabled thinking cannot set a budget or display.")
      }
      return (false, nil)
    case .string("adaptive"), .string("on"):
      guard thinking["budget_tokens"] == nil else {
        throw Invalid("Use enabled thinking to set budget_tokens.")
      }
      return (true, nil)
    case .string("enabled"):
      let minimum = 1_024
      guard case .int(let count) = thinking["budget_tokens"], count >= minimum else {
        throw Invalid("Enabled thinking requires at least 1024 budget_tokens.")
      }
      return (true, count)
    default:
      throw Invalid("Set thinking.type to enabled, adaptive or disabled.")
    }
  }
}
