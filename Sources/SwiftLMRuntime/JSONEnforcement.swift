//
//  JSONEnforcement.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "JSONEnforcement")
private let jsonInstructionPrefix =
  "You MUST respond with a single valid JSON value."

// MARK: - JSON enforcement middleware

/// Add a JSON instruction for clients that use prompt-based formatting.
/// LMD's broker sends the schema to the decoder without modifying the prompt.
public func injectJSONInstructionIfNeeded(_ json: inout [String: Any]) -> Data? {
  guard let rf = json["response_format"] as? [String: Any],
    let type = rf["type"] as? String,
    type == "json_object" || type == "json_schema"
  else { return nil }

  var instruction = """
    \(jsonInstructionPrefix) Do not include prose, \
    preamble, apology, or markdown code fences. The entire response must \
    parse with a standard JSON parser on the first try.
    """
  if type == "json_schema",
    let schema = rf["json_schema"] as? [String: Any],
    let body = schema["schema"]
  {
    if let data = try? JSONSerialization.data(withJSONObject: body, options: [.sortedKeys]),
      let text = String(data: data, encoding: .utf8)
    {
      instruction += "\n\nThe JSON must conform to this JSON schema:\n\(text)"
    }
  }

  var messages = (json["messages"] as? [[String: Any]]) ?? []
  if let idx = messages.firstIndex(where: { ($0["role"] as? String) == "system" }) {
    var msg = messages[idx]
    let existing = (msg["content"] as? String) ?? ""
    if existing.contains(instruction) {
      return nil
    }
    msg["content"] = existing.isEmpty ? instruction : existing + "\n\n" + instruction
    messages[idx] = msg
  } else {
    messages.insert(["role": "system", "content": instruction], at: 0)
  }
  json["messages"] = messages

  return try? JSONSerialization.data(withJSONObject: json)
}
