//
//  OpenAIResponses+Input.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ResponsesInput")

extension OpenAIResponses {
  static func messages(_ input: JSONValue?, cipher: ResponseReasoning) throws -> [JSONValue] {
    switch input {
    case .string(let text):
      return [.object(["role": .string("user"), "content": .string(text)])]
    case .array(let items) where !items.isEmpty:
      return try history(items, cipher: cipher)
    default:
      throw Failure.invalid("Provide input as text or a nonempty array of items.")
    }
  }

  private static func history(_ items: [JSONValue], cipher: ResponseReasoning) throws -> [JSONValue]
  {
    var messages: [JSONValue] = []
    var pending = ""
    for item in items {
      if case .object(let fields) = item, fields["type"] == .string("reasoning") {
        pending += try reasoningText(fields, cipher: cipher)
        continue
      }
      let translated = try message(item)
      guard !pending.isEmpty else {
        messages.append(translated)
        continue
      }
      guard case .object(var next) = translated, next["role"] == .string("assistant") else {
        throw Failure.invalid("Follow reasoning with an assistant message or function call.")
      }
      if case .array(let parts) = next["content"] {
        let block = JSONValue.object(["type": .string("text"), "text": .string(pending)])
        next["content"] = .array([block] + parts)
      } else {
        if case .string(let text) = next["content"] { pending += text }
        next["content"] = .string(pending)
      }
      messages.append(.object(next))
      pending = ""
    }
    guard pending.isEmpty else {
      throw Failure.invalid("Follow reasoning with an assistant message or function call.")
    }
    return messages
  }

  private static func reasoningText(_ fields: Fields, cipher: ResponseReasoning) throws -> String {
    log.debug("responses.reasoning_replayed")
    if let encrypted = fields["encrypted_content"], encrypted != .null {
      let text = try cipher.open(encrypted, id: fields["id"])
      return "<think>\n\(text)\n</think>\n"
    }
    guard case .array(let parts) = fields["content"] ?? fields["summary"], !parts.isEmpty else {
      throw Failure.invalid("Provide reasoning content or an encrypted reasoning item.")
    }
    let fragments = try parts.map { part in
      guard case .object(let block) = part,
        block["type"] == .string("reasoning_text") || block["type"] == .string("summary_text"),
        case .string(let text) = block["text"]
      else { throw Failure.invalid("Provide reasoning_text or summary_text parts.") }
      return "<think>\n\(text)\n</think>\n"
    }
    return fragments.joined()
  }

  private static func message(_ item: JSONValue) throws -> JSONValue {
    guard case .object(let fields) = item else {
      throw Failure.invalid("Provide each input item as an object.")
    }
    switch fields["type"] {
    case nil, .string("message"):
      guard case .string(let role) = fields["role"],
        ["user", "assistant", "system", "developer"].contains(role)
      else { throw Failure.invalid("Provide a valid message role.") }
      return .object(["role": .string(role), "content": try content(fields["content"], role: role)])
    case .string("function_call"), .string("custom_tool_call"):
      guard case .string(let id) = fields["call_id"], case .string(let name) = fields["name"]
      else { throw Failure.invalid("Provide a call_id and name for each tool call.") }
      if fields["type"] == .string("custom_tool_call"), id.isEmpty || name.isEmpty {
        throw Failure.invalid("Provide a nonempty call_id and name for each custom tool call.")
      }
      let arguments = try callArguments(fields)
      var call: Fields = [
        "type": .string("function"), "id": .string(id),
        "function": .object(["name": .string(name), "arguments": .string(arguments)]),
      ]
      if let namespace = fields["namespace"], namespace != .null { call["namespace"] = namespace }
      return .object(["role": .string("assistant"), "tool_calls": .array([.object(call)])])
    case .string("function_call_output"), .string("custom_tool_call_output"):
      guard case .string(let id) = fields["call_id"] else {
        throw Failure.invalid("Provide call_id for each tool result.")
      }
      return .object([
        "role": .string("tool"), "tool_call_id": .string(id),
        "content": try content(fields["output"], role: "tool"),
      ])
    default:
      throw Failure.invalid("Use a message, a function or custom tool call, or its output.")
    }
  }

  private static func callArguments(_ fields: Fields) throws -> String {
    if fields["type"] == .string("custom_tool_call") {
      guard case .string(let input) = fields["input"] else {
        throw Failure.invalid("Provide custom tool input as a string.")
      }
      let data = try JSONEncoder().encode(["input": input])
      guard let encoded = String(data: data, encoding: .utf8) else { throw Failure.backend }
      return encoded
    }
    guard case .string(let arguments) = fields["arguments"] else {
      throw Failure.invalid("Provide arguments for each function call.")
    }
    _ = try JSONDecoder().decode(Fields.self, from: Data(arguments.utf8))
    return arguments
  }

  private static func inputFile(_ fields: Fields, role: String) throws -> JSONValue {
    guard role == "user" else {
      throw Failure.invalid("Use input_file only in user messages.")
    }
    guard fields.keys.allSatisfy({ ["type", "filename", "file_data"].contains($0) }) else {
      throw Failure.invalid("Use inline file_data without file IDs, URLs, citations or passwords.")
    }
    let prefix = "data:application/pdf;base64,"
    guard case .string(let data) = fields["file_data"], !data.isEmpty, data != prefix,
      data.hasPrefix(prefix) || !data.contains(":")
    else { throw Failure.invalid("Provide file_data as base64 PDF data or a PDF data URL.") }
    let url = JSONValue.string(data.hasPrefix(prefix) ? data : prefix + data)
    return .object(["type": .string("file"), "file": .object(["file_data": url])])
  }

  private static func content(_ value: JSONValue?, role: String) throws -> JSONValue {
    if case .string(let text) = value { return .string(text) }
    guard case .array(let parts) = value, !parts.isEmpty else {
      throw Failure.invalid("Provide text or a nonempty list of content parts.")
    }
    return .array(
      try parts.map { part in
        guard case .object(let fields) = part else {
          throw Failure.invalid("Invalid content part.")
        }
        switch fields["type"] {
        case .string("input_text"), .string("output_text"):
          guard case .string(let text) = fields["text"] else {
            throw Failure.invalid("Provide text for each text part.")
          }
          return .object(["type": .string("text"), "text": .string(text)])
        case .string("input_file"):
          return try inputFile(fields, role: role)
        case .string("input_image"):
          guard case .string(let url) = fields["image_url"],
            url.hasPrefix("data:image/") || url.hasPrefix("https://") || url.hasPrefix("http://")
          else { throw Failure.invalid("Provide an HTTP, HTTPS or image data URL.") }
          var image: Fields = ["url": .string(url)]
          image["detail"] = fields["detail"]
          return .object(["type": .string("image_url"), "image_url": .object(image)])
        default:
          throw Failure.invalid("Use input_text, output_text, input_image or input_file content.")
        }
      })
  }

  private static func responseFormat(_ text: JSONValue) throws -> JSONValue? {
    guard case .object(let options) = text else {
      throw Failure.invalid("Provide text as an object.")
    }
    guard let format = options["format"] else { return nil }
    guard case .object(var fields) = format else {
      throw Failure.invalid("Provide text.format as an object.")
    }
    switch fields.removeValue(forKey: "type") {
    case .string("text"):
      return nil
    case .string("json_object"):
      return .object(["type": .string("json_object")])
    case .string("json_schema"):
      guard case .string(let name) = fields["name"], !name.isEmpty,
        case .object = fields["schema"]
      else { throw Failure.invalid("Provide text.format.name and text.format.schema.") }
      return .object(["type": .string("json_schema"), "json_schema": .object(fields)])
    default:
      throw Failure.invalid("Use text, json_object or json_schema for text.format.type.")
    }
  }

  // SwiftLM maps developer and system roles to the template's single system message.
  private static func combineInstructions(_ messages: inout [JSONValue]) {
    let prefix = messages.prefix { item in
      guard case .object(let fields) = item else { return false }
      return fields["role"] == .string("developer") || fields["role"] == .string("system")
    }
    guard prefix.count > 1 else { return }
    var parts = [JSONValue]()
    for case .object(let message) in prefix {
      switch message["content"] {
      case .string(let text):
        parts.append(.object(["type": .string("text"), "text": .string(text)]))
      case .array(let content):
        parts.append(contentsOf: content)
      default:
        return
      }
    }
    let combined = JSONValue.object(["role": .string("system"), "content": .array(parts)])
    messages.replaceSubrange(prefix.indices, with: [combined])
  }

  static func chatBody(
    _ fields: Fields, model: String, history: [JSONValue], tools: Tools
  ) throws -> Data {
    guard fields["background"] != .bool(true) else {
      throw Failure.invalid("This endpoint does not support background responses.")
    }
    var messages = history
    if let instructions = fields["instructions"], instructions != .null {
      guard case .string = instructions else {
        throw Failure.invalid("Provide instructions as text.")
      }
      messages.insert(.object(["role": .string("system"), "content": instructions]), at: 0)
    }
    combineInstructions(&messages)
    var body: Fields = ["model": .string(model), "messages": .array(messages)]
    if let text = fields["text"], text != .null {
      body["response_format"] = try responseFormat(text)
    }
    if let maximum = fields["max_output_tokens"], maximum != .null {
      guard case .int(let limit) = maximum, limit > 0 else {
        throw Failure.invalid("Provide a positive max_output_tokens value.")
      }
      body["max_tokens"] = maximum
    }
    if !tools.definitions.isEmpty { body["tools"] = .array(tools.definitions) }
    body["tool_choice"] = try tools.choice(fields["tool_choice"])
    body["parallel_tool_calls"] = fields["parallel_tool_calls"]
    body["structured_outputs"] = fields["structured_outputs"]
    body["guided_grammar"] = fields["guided_grammar"]
    body["cache_salt"] = fields["cache_salt"]
    body["priority"] = fields["priority"]
    body["timeout"] = fields["timeout"]
    try applyReasoning(fields, to: &body)
    do {
      try AdapterSampling.apply(fields, to: &body)
    } catch {
      throw Failure.invalid(error.localizedDescription)
    }
    log.debug("responses.input_converted")
    return try JSONEncoder().encode(body)
  }

  private static func applyReasoning(_ fields: Fields, to body: inout Fields) throws {
    guard fields["reasoning_effort"] == nil, fields["thinking"] == nil
    else { throw Failure.invalid("Use reasoning.effort and thinking_token_budget for Responses.") }
    let reasoning = try reasoningOptions(fields["reasoning"])
    let budgets = try ["thinking_token_budget", "thinking_budget"].map { key -> Int? in
      guard let value = fields[key], value != .null else { return nil }
      guard case .int(let count) = value else {
        throw Failure.invalid("Use an integer for \(key).")
      }
      return count
    }
    var template: Fields?
    if let kwargs = fields["chat_template_kwargs"], kwargs != .null {
      guard case .object(let values) = kwargs else {
        throw Failure.invalid("Provide chat_template_kwargs as an object.")
      }
      template = values
    }
    do {
      let options = try AnthropicMessages.ThinkingOptions(
        template: template,
        explicit: fields["enable_thinking"],
        budgets: budgets,
        effort: reasoning["effort"],
        preserve: fields["preserve_thinking"])
      let requested = reasoning["summary"] == .string("auto") || options.budget != nil
      try options.apply(to: &body, enabled: requested ? .bool(true) : nil)
    } catch {
      throw Failure.invalid(error.localizedDescription)
    }
    if body["response_format"] != nil, body["enable_thinking"] == .bool(true) {
      throw Failure.invalid("SwiftLM cannot combine guided JSON and thinking.")
    }
  }

  private static func reasoningOptions(_ value: JSONValue?) throws -> Fields {
    guard let value, value != .null else { return [:] }
    guard case .object(let options) = value,
      options.keys.allSatisfy({ ["effort", "summary"].contains($0) })
    else { throw Failure.invalid("Provide reasoning as an object with effort or summary.") }
    if let summary = options["summary"], summary != .null, summary != .string("auto") {
      throw Failure.invalid("SwiftLM supports only auto for reasoning.summary.")
    }
    return options
  }
}
