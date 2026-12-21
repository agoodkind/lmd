//
//  QwenChatTemplate.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

public enum QwenChatTemplate {
  public static func compatible(_ source: String) -> String {
    // Older Qwen3 templates discard reasoning before the latest user message.
    if !source.contains("preserve_thinking"),
      source.contains("message.reasoning_content is defined"),
      source.contains("ns.last_query_index")
    {
      return source.replacingOccurrences(
        of: "{%- if loop.index0 > ns.last_query_index %}",
        with:
          "{%- if (preserve_thinking | default(false)) or loop.index0 > ns.last_query_index %}"
      )
    }
    return compatibleToolLoop(source)
  }

  private static func compatibleToolLoop(_ source: String) -> String {
    // The Qwen4 tool-order loop uses the Swift Jinja keyword "call" as an identifier.
    guard let start = source.range(of: "for call in message.get('tool_calls') or []"),
      let end = source.range(of: "endfor", range: start.upperBound..<source.endIndex)
    else { return source }
    let scope = start.lowerBound..<end.lowerBound
    let loop = String(source[scope]).replacingOccurrences(
      of: #"\bcall(?=\s+(in|is)\b|\.(id\b|get\())"#,
      with: "qwen_tool_entry",
      options: .regularExpression)
    return source.replacingCharacters(in: scope, with: loop)
  }

  /// Give templates that emit their own thinking delimiters the prior reasoning separately.
  public static func messages(_ messages: [Message], template: String) -> [Message] {
    guard template.contains("reasoning_content"), template.contains("<think>") else {
      return messages
    }
    return messages.map { message in
      guard message["role"] as? String == "assistant", message["reasoning_content"] == nil
      else { return message }
      var result = message
      if let text = message["content"] as? String, let split = split(text) {
        result["reasoning_content"] = split.reasoning
        result["content"] = split.answer
      } else if var parts = message["content"] as? [Message],
        let first = parts.first, first["type"] as? String == "text",
        let text = first["text"] as? String, let split = split(text)
      {
        result["reasoning_content"] = split.reasoning
        parts[0]["text"] = split.answer
        result["content"] = parts
      }
      return result
    }
  }

  private static func split(_ value: String) -> (reasoning: String, answer: String)? {
    let opening = "<think>"
    guard value.hasPrefix(opening), let end = value.range(of: "</think>") else { return nil }
    let inner = value[..<end.lowerBound].dropFirst(opening.count)
    return (
      String(inner).trimmingCharacters(in: .newlines),
      String(value[end.upperBound...]).trimmingCharacters(in: .newlines)
    )
  }
}
