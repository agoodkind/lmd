//
//  ResponseOutput.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ResponseOutput")

struct ResponseOutput {
  typealias Fields = OpenAIResponses.Fields
  private typealias Failure = OpenAIResponses.Failure

  struct FunctionCall {
    private let identifier = UUID().uuidString
    var id = ""
    var name = ""
    var namespace: String?
    var arguments = ""
    var customInput: String?

    var itemID: String { (customInput == nil ? "fc_" : "ctc_") + identifier }

    var chatCall: JSONValue {
      var call: Fields = [
        "id": .string(id), "type": .string("function"),
        "function": .object(["name": .string(name), "arguments": .string(arguments)]),
      ]
      call["namespace"] = namespace.map(JSONValue.string)
      return .object(call)
    }

    func item(status: String) -> JSONValue {
      var item: Fields = [
        "id": .string(itemID), "status": .string(status),
        "call_id": .string(id), "name": .string(name),
      ]
      item["type"] = .string(customInput == nil ? "function_call" : "custom_tool_call")
      let value = status == "in_progress" ? "" : (customInput ?? arguments)
      item[customInput == nil ? "arguments" : "input"] = .string(value)
      item["namespace"] = namespace.map(JSONValue.string)
      return .object(item)
    }
  }

  struct Part {
    let id: String
    let reasoning: Bool
    var text: String
    var encrypted: String?

    func content(_ value: String) -> JSONValue {
      if reasoning { return .object(["type": .string("summary_text"), "text": .string(value)]) }
      return .object([
        "type": .string("output_text"), "text": .string(value),
        "annotations": .array([]), "logprobs": .array([]),
      ])
    }

    func item(status: String) -> JSONValue {
      let opening = status == "in_progress"
      var fields: Fields = ["id": .string(id), "status": .string(status)]
      if reasoning {
        fields["type"] = .string("reasoning")
        if let encrypted {
          fields["summary"] = .array([])
          fields["encrypted_content"] = .string(encrypted)
          return .object(fields)
        }
        fields["summary"] = .array(opening ? [] : [content(text)])
        let part = JSONValue.object(["type": .string("reasoning_text"), "text": .string(text)])
        fields["content"] = .array(opening ? [] : [part])
        fields["encrypted_content"] = .null
      } else {
        fields["type"] = .string("message")
        fields["role"] = .string("assistant")
        fields["content"] = .array(opening ? [] : [content(text)])
      }
      return .object(fields)
    }
  }

  struct Change {
    let index: Int
    let delta: String
  }

  private(set) var parts: [Part] = []
  private var calls: [Int: FunctionCall] = [:]
  private var usage: OpenAIResponses.Completion.Usage?
  private var timings: Fields?
  private var reason: String?
  private let toolNames: [String: OpenAIResponses.ToolName]

  private let encryption: ResponseReasoning?

  init(request: OpenAIResponses.Prepared) {
    toolNames = request.toolNames
    encryption = request.encryption
  }

  func hidesText(at index: Int) -> Bool {
    encryption != nil && parts[index].reasoning
  }

  mutating func item(at index: Int, status: String) throws -> JSONValue {
    // The stream and the final response must reuse the same authenticated item.
    if let encryption, parts[index].reasoning, parts[index].encrypted == nil {
      let part = parts[index]
      parts[index].encrypted = try encryption.seal(part.text, id: part.id)
    }
    return parts[index].item(status: status)
  }

  var assistant: JSONValue {
    let text =
      parts
      .map { part in
        part.reasoning ? "<think>\n\(part.text)\n</think>\n" : part.text
      }
      .joined()
    var fields: Fields = ["role": .string("assistant"), "content": .string(text)]
    if !calls.isEmpty {
      fields["tool_calls"] = .array(functions.map(\.chatCall))
    }
    return .object(fields)
  }

  var status: String {
    reason == "length" || reason == "content_filter" ? "incomplete" : "completed"
  }

  @discardableResult
  mutating func append(_ chunk: OpenAIResponses.Completion) throws -> [Change] {
    if chunk.error != nil { throw Failure.backend }
    if let counts = chunk.usage { usage = counts }
    if let metrics = chunk.timings { timings = metrics }
    guard let choice = chunk.choices?.first else { return [] }
    if let finish = choice.finishReason { reason = finish }
    guard let output = choice.message ?? choice.delta else { return [] }
    var changes: [Change] = []
    if let value = output.reasoningContent, !value.isEmpty {
      changes.append(append(value, reasoning: true))
    }
    if let value = output.content, !value.isEmpty {
      changes.append(append(value, reasoning: false))
    }
    appendCalls(output.toolCalls ?? [])
    return changes
  }

  private mutating func appendCalls(_ updates: [OpenAIResponses.Completion.Call]) {
    for (offset, call) in updates.enumerated() {
      let index = call.index ?? offset
      if let id = call.id { calls[index, default: FunctionCall()].id = id }
      if let name = call.function?.name { calls[index, default: FunctionCall()].name += name }
      if let arguments = call.function?.arguments {
        calls[index, default: FunctionCall()].arguments += arguments
      }
    }
  }

  private mutating func append(_ value: String, reasoning: Bool) -> Change {
    if parts.last?.reasoning != reasoning {
      let prefix = reasoning ? "rs_" : "msg_"
      parts.append(Part(id: prefix + UUID().uuidString, reasoning: reasoning, text: ""))
    }
    let index = parts.count - 1
    parts[index].text += value
    return Change(index: index, delta: value)
  }

  private(set) var functions: [FunctionCall] = []

  private func resolveCalls() throws -> [FunctionCall] {
    try calls.keys.sorted().map { index in
      guard var call = calls[index], !call.id.isEmpty, !call.name.isEmpty else {
        throw Failure.backend
      }
      let custom = toolNames[call.name]?.custom == true
      if custom || status == "completed" {
        let arguments = try JSONDecoder().decode(Fields.self, from: Data(call.arguments.utf8))
        if custom {
          guard arguments.count == 1, case .string(let input) = arguments["input"] else {
            throw Failure.backend
          }
          call.customInput = input
        }
      }
      if let original = toolNames[call.name] {
        call.name = original.name
        call.namespace = original.namespace
      }
      return call
    }
  }

  mutating func finalize(_ request: OpenAIResponses.Prepared) throws -> Fields {
    guard let reason, ["stop", "length", "content_filter", "tool_calls"].contains(reason),
      reason != "tool_calls" || !calls.isEmpty
    else { throw Failure.backend }
    var items: [JSONValue] = []
    for index in parts.indices {
      let state = index == parts.count - 1 ? status : "completed"
      items.append(try item(at: index, status: state))
    }
    functions = try resolveCalls()
    items.append(contentsOf: functions.map { $0.item(status: status) })

    var fields = request.attributes
    fields["status"] = .string(status)
    fields["output"] = .array(items)
    fields["timings"] = timings.map(JSONValue.object)
    if status == "incomplete" {
      let detail = reason == "length" ? "max_output_tokens" : "content_filter"
      fields["incomplete_details"] = .object(["reason": .string(detail)])
    }
    if let usage {
      let (total, overflow) = usage.promptTokens.addingReportingOverflow(usage.completionTokens)
      guard !overflow else { throw Failure.backend }
      var counts: Fields = [
        "input_tokens": .int(usage.promptTokens), "output_tokens": .int(usage.completionTokens),
        "total_tokens": .int(total),
      ]
      if let prompt = usage.promptTokensDetails {
        var details = prompt.diagnostics
        if let cached = prompt.cachedTokens {
          details["cached_tokens"] = .int(cached)
          details["cache_write_tokens"] = .int(0)
        }
        if !details.isEmpty { counts["input_tokens_details"] = .object(details) }
      }
      if let tokens = usage.completionTokensDetails?.reasoningTokens {
        counts["output_tokens_details"] = .object(["reasoning_tokens": .int(tokens)])
      }
      fields["usage"] = .object(counts)
    }
    log.debug("responses.output_converted")
    return fields
  }
}
