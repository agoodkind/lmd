//
//  OpenJevState.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

/// Separate the screenshot before rendering state fields into the OpenJev prompt.
struct OpenJevState {
  struct Entry {
    let letter: Character
    let key: String
    let description: String
  }

  private static let screenshotThreshold = 2_000
  private static let history = ["previous_actions", "history", "recent_actions"]
  let image: String?
  let text: String
  private let fields: [String: JSONValue]

  init(_ state: JSONValue, images: [String]?) throws {
    var urls = images ?? []
    switch state {
    case .string(let source):
      text = source
      fields = [:]
    case .object(var object):
      let originalCount = object.count
      for key in ["screenshot", "image"] {
        guard case .string(let value) = object[key],
          value.hasPrefix("data:image") || value.count > Self.screenshotThreshold
        else { continue }
        urls.append(value.hasPrefix("data:image") ? value : "data:image/png;base64," + value)
        object.removeValue(forKey: key)
      }
      fields = object
      text =
        object.isEmpty && originalCount > 0
        ? "(see screenshot)" : try Self.render(.object(object))
    default:
      throw ScoringError(
        "state", "Provide OpenJev text or an object with optional screenshot data.")
    }
    guard urls.count <= 1 else {
      throw ScoringError("images", "Provide at most one image for OpenJev.")
    }
    image = urls.first
  }

  private static func present(_ value: JSONValue) -> Bool {
    switch value {
    case .null: false
    case .bool(let flag): flag
    case .int(let number): number != 0
    case .double(let number): number != 0
    case .string(let string): !string.isEmpty
    case .array(let list): !list.isEmpty
    case .object(let object): !object.isEmpty
    }
  }

  private static func render(_ value: JSONValue, literal: Bool = false) throws -> String {
    switch value {
    case .array(let list):
      return try "[" + list.map { try render($0, literal: literal) }.joined(separator: ", ") + "]"
    case .object(let object):
      let ordered = object.sorted { $0.key < $1.key }
      let entries = try ordered.map { key, field in
        try render(.string(key), literal: literal) + ": " + render(field, literal: literal)
      }
      return "{" + entries.joined(separator: ", ") + "}"
    case .null where literal:
      return "None"
    case .bool(let flag) where literal:
      return flag ? "True" : "False"
    case .string(let string) where literal:
      let quote = string.contains("'") && !string.contains("\"") ? "\"" : "'"
      let escaped = string.replacingOccurrences(of: "\\", with: "\\\\")
        .replacingOccurrences(of: quote, with: "\\" + quote)
        .replacingOccurrences(of: "\n", with: "\\n")
        .replacingOccurrences(of: "\r", with: "\\r")
        .replacingOccurrences(of: "\t", with: "\\t")
      return quote + escaped + quote
    default:
      let encoder = JSONEncoder()
      encoder.outputFormatting = .withoutEscapingSlashes
      guard let json = String(data: try encoder.encode(value), encoding: .utf8) else {
        throw ScoringError("state", "Cannot encode OpenJev state as UTF-8.")
      }
      return json
    }
  }

  private static func plain(_ value: JSONValue, literal: Bool = false) throws -> String {
    if case .string(let string) = value { return string }
    return try render(value, literal: literal)
  }

  private func task(_ instructions: JSONValue) throws -> String? {
    if let task = fields["task"], Self.present(task) { return try Self.plain(task, literal: true) }
    let source: JSONValue
    if case .string(let raw) = instructions, raw.hasPrefix("{") {
      let decoder = JSONDecoder()
      decoder.allowsJSON5 = true
      do {
        source = try decoder.decode(JSONValue.self, from: Data(raw.utf8))
      } catch is DecodingError {
        // A plain question that starts with a brace can still use the state layout.
        return nil
      }
    } else {
      source = instructions
    }
    guard case .object(let fields) = source, let goal = fields["goal"], Self.present(goal) else {
      return nil
    }
    return try Self.plain(goal)
  }

  func prompt(
    instructions: JSONValue, suffix: String, options: [Entry]
  ) throws -> String {
    guard instructions != .null else {
      throw ScoringError("instructions", "Provide OpenJev instructions.")
    }
    let question = try Self.plain(instructions, literal: true) + suffix
    if image != nil, let task = try task(instructions) {
      let recent = Self.history.compactMap { fields[$0] }.first(where: Self.present)
      let items: [JSONValue]
      if case .array(let entries) = recent {
        items = entries
      } else {
        items = recent.map { [$0] } ?? []
      }
      let previous = try items.map { try "- " + Self.plain($0) }.joined(separator: "\n")
      var head = "Task: \(task)\nPrevious actions:\n\(previous.isEmpty ? "- (none)" : previous)\n"
      let extra = fields.filter { $0.key != "task" && !Self.history.contains($0.key) }
      if !extra.isEmpty { head += "Context: \(try Self.render(.object(extra)))\n" }
      let shown =
        fields["task"] != nil
        ? "The screenshot shows the current page with candidate elements marked by red letters."
        : "The screenshot shows the current page; candidate elements:"
      let marks = options.map { option in
        "[\(option.letter)] \(option.description.isEmpty ? option.key : option.description)"
      }
      .joined(separator: "\n")
      return "\(head)\n\(shown)\n\(marks)\n\n\(question) Answer with the letter only."
    }
    let lead = image == nil ? "" : "The screenshot shows the current screen.\n"
    let rows = options.map { "[\($0.letter)] \($0.key): \($0.description)" }.joined(separator: "\n")
    return "\(lead)State:\n\(text)\n\nQuestion: \(question)\nOptions:\n\(rows)"
      + "\n\nAnswer with the letter of the best option only."
  }
}
