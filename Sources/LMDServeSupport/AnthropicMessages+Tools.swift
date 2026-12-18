//
//  AnthropicMessages+Tools.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "AnthropicTools")

// MARK: - AnthropicMessages

extension AnthropicMessages {
  struct Tool: Decodable {
    let name: String
    let description: String?
    let inputSchema: Fields
    let deferLoading: Bool

    private enum CodingKeys: CodingKey {
      case name, description, inputSchema, deferLoading
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: CodingKeys.self)
      name = try fields.decode(String.self, forKey: .name)
      description = try fields.decodeIfPresent(String.self, forKey: .description)
      inputSchema = try fields.decode(Fields.self, forKey: .inputSchema)
      deferLoading = try fields.decodeIfPresent(Bool.self, forKey: .deferLoading) ?? false
    }

    var definition: JSONValue {
      var function: Fields = ["name": .string(name), "parameters": .object(inputSchema)]
      function["description"] = description.map(JSONValue.string)
      return .object(["type": .string("function"), "function": .object(function)])
    }
  }

  static func text(_ value: JSONValue, toolResult: Bool = false) throws -> String {
    if case .string(let string) = value { return string }
    guard case .array(let blocks) = value else { throw Invalid("Provide text or text blocks.") }
    let strings = try blocks.map { block in
      if toolResult, case .object(let fields) = block, fields["type"] == .string("tool_reference") {
        let name = try toolName(fields["tool_name"])
        return "\nAvailable tool: \(name)\n"
      }
      if case .object(let fields) = block, fields["type"] == .string("document") {
        throw Invalid("Use PDF documents only in user messages.")
      }
      guard case .object(let fields) = block, fields["type"] == .string("text"),
        case .string(let string) = fields["text"]
      else { throw Invalid("Provide a text block with a text field.") }
      return string
    }
    return strings.joined(separator: "\n")
  }
  private static func toolName(_ field: JSONValue?) throws -> String {
    let limit = 256
    guard case .string(let name) = field, (1...limit).contains(name.unicodeScalars.count),
      name == name.trimmingCharacters(in: .whitespacesAndNewlines),
      name.utf8.elementsEqual(name.precomposedStringWithCanonicalMapping.utf8),
      name.rangeOfCharacter(from: CharacterSet(charactersIn: "<>").union(.newlines)) == nil
    else { throw Invalid("Provide a valid tool name.") }
    return name
  }

  // Chat templates declare tools once. Retain removed definitions for later references.
  struct ToolSet {
    var tools: [Tool]
    var removed = Set<String>()
    var referenced = Set<String>()
    var changed = false

    var definitions: [JSONValue] {
      tools.compactMap { tool in
        guard !removed.contains(tool.name) else { return nil }
        guard !tool.deferLoading || referenced.contains(tool.name) else { return nil }
        return tool.definition
      }
    }

    mutating func observe(role: String, content: JSONValue) throws {
      guard role == "user", case .array(let blocks) = content else { return }
      for block in blocks {
        guard case .object(let result) = block, result["type"] == .string("tool_result"),
          case .array(let content) = result["content"]
        else { continue }
        for part in content {
          guard case .object(let fields) = part, fields["type"] == .string("tool_reference")
          else { continue }
          let name = try toolName(fields["tool_name"])
          guard tools.contains(where: { $0.name == name }) else {
            throw Invalid("Declare the referenced tool \(name) before returning a tool_reference.")
          }
          referenced.insert(name)
        }
      }
    }

    mutating func systemText(_ content: JSONValue, allowChanges: Bool) throws -> String? {
      let header = "x-anthropic-billing-header:"
      if case .string(let value) = content { return value.hasPrefix(header) ? nil : value }
      guard case .array(let blocks) = content else {
        throw Invalid("Provide system text or an array of system blocks.")
      }
      var parts: [JSONValue] = []
      for block in blocks {
        if case .object(let fields) = block, fields["type"] == .string("text"),
          case .string(let value) = fields["text"], value.hasPrefix(header)
        {
          continue
        }
        guard allowChanges, case .object(let fields) = block,
          case .string(let kind) = fields["type"],
          kind == "tool_addition" || kind == "tool_removal"
        else {
          parts.append(block)
          continue
        }
        guard case .object(let tool) = fields["tool"] else {
          throw Invalid("Provide a tool for \(kind).")
        }
        try update(tool, adding: kind == "tool_addition")
      }
      guard !parts.isEmpty else { return nil }
      return try text(.array(parts))
    }

    mutating func update(_ tool: Fields, adding: Bool) throws {
      if !changed, Set(tools.map(\.name)).count != tools.count {
        throw Invalid("Declare each tool only once.")
      }
      changed = true
      log.debug("messages.tools_changed adding=\(adding, privacy: .public)")
      if adding, tool["type"] == .string("tool_definition"), let value = tool["definition"] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let definition: Tool
        do {
          definition = try decoder.decode(Tool.self, from: JSONEncoder().encode(value))
        } catch {
          throw Invalid("Provide a tool definition with a name and input_schema.")
        }
        let name = try toolName(.string(definition.name))
        if let index = tools.firstIndex(where: { $0.name == name }) {
          tools[index] = definition
        } else {
          tools.append(definition)
        }
        removed.remove(name)
        return
      }
      let name = try toolName(tool["name"])
      guard tool["type"] == .string("tool_reference"), tools.contains(where: { $0.name == name })
      else { throw Invalid("Reference a previously declared tool.") }
      if adding {
        removed.remove(name)
        referenced.insert(name)
      } else {
        removed.insert(name)
      }
    }
  }
}
