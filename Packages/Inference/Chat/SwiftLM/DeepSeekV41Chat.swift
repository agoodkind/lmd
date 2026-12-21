//
//  DeepSeekV41Chat.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "DeepSeekV41Chat")

/// DeepSeek V4.1's text protocol uses role tokens, grouped DSML calls and ordered tool results.
enum DeepSeekV41Chat {
  private static let begin = "<｜begin▁of▁sentence｜>"
  private static let end = "<｜end▁of▁sentence｜>"
  private static let system = "<｜System｜>"
  private static let user = "<｜User｜>"
  private static let assistant = "<｜Assistant｜>"
  static let imageMarker = "<｜deepseek_image｜>"

  private struct ToolResult {
    let slot: Int
    let rank: Int
    let value: String
  }

  private struct Turn {
    let role: String
    var body: String
    var reasoning = ""
  }

  static func render(
    _ messages: [ChatCompletionRequest.Message],
    tools: [[String: any Sendable]]?,
    context: [String: any Sendable],
    includeImageMarkers: Bool = false
  ) throws -> String {
    var turns = try history(messages, includeImageMarkers: includeImageMarkers)
    let thinking = context["enable_thinking"] as? Bool == true
    let hasTools = tools?.isEmpty == false
    if let tools, !tools.isEmpty {
      if turns.first?.role != "system" { turns.insert(Turn(role: "system", body: ""), at: 0) }
      turns[0].body += "\n\n" + (try toolPrompt(tools))
    }
    var output = begin
    if thinking || turns.first?.role == "system" { output += system }
    if thinking {
      let budget = try effort(context["reasoning_effort"])
      output +=
        "Reasoning Effort: \(budget) (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    }
    let latest = turns.lastIndex { $0.role != "assistant" } ?? 0
    for (index, turn) in turns.enumerated() {
      let showReasoning = thinking && (hasTools || index >= latest)
      switch turn.role {
      case "assistant":
        if showReasoning { output += turn.reasoning + "</think>" }
        output += turn.body + end
        continue
      case "system":
        if index > 0 { output += system }
      default:
        output += user
      }
      output += turn.body
      if turn.role == "user" || index > 0,
        index + 1 == turns.count || turns[index + 1].role == "assistant"
      {
        output += assistant + (showReasoning ? "<think>" : "</think>")
      }
    }
    return output
  }

  private static func effort(_ raw: (any Sendable)?) throws -> Int {
    let low = 50
    let high = 75
    let maximum = 100
    if let number = raw as? Int, (1...maximum).contains(number) { return number }
    switch raw as? String {
    case "low": return low
    case "high": return high
    case "max": return maximum
    case nil where raw == nil: return high
    default:
      throw ChatConstraint.invalid(
        .reasoningEffort, "Use low, high, max or a budget from 1 to 100.")
    }
  }

  private static func history(
    _ messages: [ChatCompletionRequest.Message], includeImageMarkers: Bool
  ) throws -> [Turn] {
    var turns: [Turn] = []
    var order: [String: Int] = [:]
    var start = 0
    while start < messages.count {
      let message = messages[start]
      switch message.role {
      case "system", "developer":
        turns.append(Turn(role: "system", body: message.textContent))
      case "assistant":
        order.removeAll(keepingCapacity: true)
        let calls = message.tool_calls ?? []
        for (index, call) in calls.enumerated() {
          guard !call.id.isEmpty, order.updateValue(index, forKey: call.id) == nil else {
            throw ChatConstraint.invalid(.messages, "Provide a distinct ID for each tool call.")
          }
        }
        let body = try message.textContent + invocations(calls)
        turns.append(
          Turn(
            role: "assistant",
            body: body,
            reasoning: message.reasoning_content ?? message.reasoning ?? ""))
      case "user", "tool":
        var blocks: [String] = []
        var results: [ToolResult] = []
        while start < messages.count, ["tool", "user"].contains(messages[start].role) {
          let part = messages[start]
          if part.role == "tool" {
            guard let id = part.tool_call_id, let rank = order.removeValue(forKey: id) else {
              throw ChatConstraint.invalid(
                .messages, "Match each result to a previous tool_call_id.")
            }
            results.append(
              ToolResult(
                slot: blocks.count,
                rank: rank,
                value: "<tool_result>" + part.textContent + "</tool_result>"))
          }
          blocks.append(try userContent(part, includeImageMarkers: includeImageMarkers))
          start += 1
        }
        // The wire protocol omits IDs. Keep text in place and order results by the original calls.
        for (slot, ordered) in zip(results, results.sorted(by: { $0.rank < $1.rank })) {
          blocks[slot.slot] = ordered.value
        }
        turns.append(Turn(role: "user", body: blocks.joined(separator: "\n\n")))
        continue
      default:
        throw ChatConstraint.invalid(.messages, "Use a supported DeepSeek V4.1 text role.")
      }
      start += 1
    }
    return turns
  }

  private static func userContent(
    _ message: ChatCompletionRequest.Message, includeImageMarkers: Bool
  ) throws -> String {
    guard includeImageMarkers, message.role == "user", case .parts(let parts) = message.content
    else { return message.textContent }
    return try parts.map { part in
      switch part.type {
      case "image_url" where part.imageUrl?.url.isEmpty == false:
        return imageMarker
      case "text" where part.text != nil:
        return part.text ?? ""
      default:
        throw ChatConstraint.invalid(
          .messages, "Use text or image_url parts for DeepSeek V4.1 vision.")
      }
    }
    .joined(separator: "\n\n")
  }

  private static func toolPrompt(_ tools: [[String: any Sendable]]) throws -> String {
    let schemas = try tools.map { tool -> String in
      guard let function = tool["function"], JSONSerialization.isValidJSONObject(function) else {
        throw ChatConstraint.invalid(.tools, "Provide valid DeepSeek function schemas.")
      }
      let bytes = try JSONSerialization.data(
        withJSONObject: function, options: [.sortedKeys, .withoutEscapingSlashes])
      guard let encoded = String(data: bytes, encoding: .utf8) else {
        throw ChatConstraint.invalid(.tools, "Provide valid DeepSeek function schemas.")
      }
      return encoded
    }
    return """
      ## Tools

      Write tool calls in this format. Include one invoke element per call.

      <｜DSML｜ calls>
      <｜DSML｜ invoke name="$TOOL_NAME">
      <｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
      </｜DSML｜ invoke>
      </｜DSML｜ calls>

      Use string="true" for literal strings and string="false" for JSON values.
      Finish any <think> section with </think> before calling tools.

      ### Available Tool Schemas

      \(schemas.joined(separator: "\n"))

      Use only the listed tools and their parameter schemas.

      """
  }

  private static func invocations(_ calls: [ToolCallResponse]) throws -> String {
    guard !calls.isEmpty else { return "" }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    let entries = try calls.map { call -> String in
      let arguments = try JSONDecoder().decode(
        [String: JSONValue].self, from: Data(call.function.arguments.utf8))
      let parameters = try arguments.keys.sorted().map { key -> String in
        guard let value = arguments[key], valid(key) else {
          throw ChatConstraint.invalid(.messages, "Provide a valid DSML parameter name.")
        }
        let literal: Bool
        let text: String
        if case .string(let string) = value {
          literal = true
          text = string
        } else {
          literal = false
          guard let encoded = String(data: try encoder.encode(value), encoding: .utf8) else {
            throw ChatConstraint.invalid(.messages, "Provide UTF-8 tool arguments.")
          }
          text = encoded
        }
        guard !text.contains("｜DSML｜") else {
          throw ChatConstraint.invalid(
            .messages, "Remove DSML control markers from tool arguments.")
        }
        return "<｜DSML｜ parameter name=\"\(key)\" string=\"\(literal)\">\(text)</｜DSML｜ parameter>"
      }
      let name = call.function.name
      guard valid(name) else {
        throw ChatConstraint.invalid(.messages, "Provide a valid DSML tool name.")
      }
      return
        "<｜DSML｜ invoke name=\"\(name)\">\n\(parameters.joined(separator: "\n"))\n</｜DSML｜ invoke>"
    }
    return "\n\n<｜DSML｜ calls>\n" + entries.joined(separator: "\n") + "\n</｜DSML｜ calls>"
  }

  private static func valid(_ name: String) -> Bool {
    !name.isEmpty && !name.contains { $0.isNewline || $0 == "\"" || $0 == "<" || $0 == ">" }
  }
}
