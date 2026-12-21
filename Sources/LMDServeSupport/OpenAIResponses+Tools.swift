//
//  OpenAIResponses+Tools.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ResponsesTools")

// MARK: - OpenAIResponses

extension OpenAIResponses {
  struct ToolName: Hashable, Sendable {
    let namespace: String?
    let name: String
    var custom = false
  }

  /// Store original names in history. Each request may supply a different set of tools.
  struct Tools {
    private var reserved = Set<String>()
    private var aliases: [ToolName: String] = [:]
    private(set) var originals: [String: ToolName] = [:]
    private(set) var definitions: [JSONValue] = []

    init(_ fields: Fields, history: [JSONValue]) throws {
      var functions: [(ToolName, Fields)] = []
      if fields["tool_choice"] != .string("none"), let tools = fields["tools"] {
        guard case .array(let values) = tools else {
          throw Failure.invalid("Provide tools as an array.")
        }
        for value in values {
          functions.append(contentsOf: try Self.expand(value))
        }
      }
      for (tool, _) in functions where tool.namespace == nil { reserved.insert(tool.name) }
      for entry in history { reservePlainNames(entry) }
      var seen = Set<ToolName>()
      for (tool, attributes) in functions {
        guard seen.insert(tool).inserted else {
          throw Failure.invalid("Duplicate tool name in the same namespace.")
        }
        let selected = alias(for: tool)
        var definition: Fields = ["name": .string(selected)]
        definition["description"] = attributes["description"]
        if attributes["type"] == .string("custom") {
          definition["parameters"] = try Self.customParameters(attributes["format"])
          var original = tool
          original.custom = true
          originals[selected] = original
        } else {
          definition["parameters"] = attributes["parameters"]
          definition["strict"] = attributes["strict"]
        }
        definitions.append(.object(["type": .string("function"), "function": .object(definition)]))
      }
      log.debug("tools.expanded count=\(functions.count, privacy: .public)")
    }

    func choice(_ value: JSONValue?) throws -> JSONValue? {
      switch value {
      case nil, .string("auto"), .string("none"), .string("required"):
        return value
      case .object(let fields):
        let custom = fields["type"] == .string("custom")
        guard custom || fields["type"] == .string("function"),
          case .string(let name) = fields["name"], !name.isEmpty
        else { throw Failure.invalid("Specify a function or custom tool name for tool_choice.") }
        let selected: String
        if let scope = fields["namespace"], scope != .null {
          guard case .string(let namespace) = scope,
            let alias = aliases[ToolName(namespace: namespace, name: name)]
          else { throw Failure.invalid("Select a tool from the requested namespace.") }
          selected = alias
        } else {
          guard originals[name]?.namespace == nil else {
            throw Failure.invalid("Specify the namespace and original tool name.")
          }
          selected = name
        }
        guard (originals[selected]?.custom ?? false) == custom else {
          throw Failure.invalid("Select a declared tool with a matching type and name.")
        }
        return .object([
          "type": .string("function"), "function": .object(["name": .string(selected)]),
        ])
      default:
        throw Failure.invalid("Use auto, none, required or a named tool for tool_choice.")
      }
    }

    private static func expand(_ value: JSONValue) throws -> [(ToolName, Fields)] {
      guard case .object(let fields) = value, case .string(let name) = fields["name"],
        !name.isEmpty
      else { throw Failure.invalid("Provide a name for each tool.") }
      if fields["type"] == .string("function") || fields["type"] == .string("custom") {
        return [(ToolName(namespace: nil, name: name), fields)]
      }
      guard fields["type"] == .string("namespace"), case .array(let children) = fields["tools"]
      else {
        throw Failure.invalid("Use function or custom tools, or a namespace with a tools array.")
      }
      return try children.map { child in
        guard case .object(let function) = child,
          function["type"] == .string("function") || function["type"] == .string("custom"),
          case .string(let key) = function["name"], !key.isEmpty
        else {
          throw Failure.invalid("Namespaces require named function or custom tools.")
        }
        return (ToolName(namespace: name, name: key), function)
      }
    }

    private static func customParameters(_ format: JSONValue?) throws -> JSONValue {
      let description: String
      let plain: JSONValue = .object(["type": .string("text")])
      guard case .object(let fields) = format ?? plain else {
        throw Failure.invalid("Provide the custom tool format as an object.")
      }
      switch fields["type"] {
      case .string("text"):
        description = "Provide the tool input as plain text."
      case .string("grammar"):
        guard case .string(let syntax) = fields["syntax"], ["lark", "regex"].contains(syntax),
          case .string(let grammar) = fields["definition"], !grammar.isEmpty
        else { throw Failure.invalid("Provide a lark or regex grammar with a definition.") }
        description = "Write the tool input using this \(syntax) grammar.\n\(grammar)"
      default:
        throw Failure.invalid("Set the custom tool format type to text or grammar.")
      }
      let input: JSONValue = .object([
        "type": .string("string"), "description": .string(description),
      ])
      return .object([
        "type": .string("object"), "properties": .object(["input": input]),
        "required": .array([.string("input")]), "additionalProperties": .bool(false),
      ])
    }

    private mutating func reservePlainNames(_ entry: JSONValue) {
      guard case .object(let message) = entry, case .array(let calls) = message["tool_calls"] else {
        return
      }
      for case .object(let call) in calls where call["namespace"] == nil {
        if case .object(let function) = call["function"], case .string(let name) = function["name"]
        {
          reserved.insert(name)
        }
      }
    }

    private mutating func alias(for tool: ToolName) -> String {
      guard let namespace = tool.namespace else { return tool.name }
      if let existing = aliases[tool] { return existing }
      let limit = 64
      let base = String(
        "\(namespace)__\(tool.name)".map { character in
          character.isASCII && (character.isLetter || character.isNumber || character == "-")
            ? character : "_"
        })
      var candidate = String(base.prefix(limit))
      var counter = 0
      while !reserved.insert(candidate).inserted {
        counter += 1
        let suffix = "_\(counter)"
        candidate = String(base.prefix(limit - suffix.count)) + suffix
      }
      aliases[tool] = candidate
      originals[candidate] = tool
      return candidate
    }

    mutating func chatHistory(_ history: [JSONValue]) throws -> [JSONValue] {
      try history.map { entry in
        guard case .object(var message) = entry, case .array(let calls) = message["tool_calls"]
        else {
          return entry
        }
        message["tool_calls"] = .array(
          try calls.map { value in
            guard case .object(var call) = value, let scope = call.removeValue(forKey: "namespace")
            else {
              return value
            }
            guard case .string(let namespace) = scope, !namespace.isEmpty,
              case .object(var function) = call["function"],
              case .string(let name) = function["name"],
              !name.isEmpty
            else { throw Failure.invalid("Invalid namespaced function call.") }
            function["name"] = .string(alias(for: ToolName(namespace: namespace, name: name)))
            call["function"] = .object(function)
            return .object(call)
          })
        return .object(message)
      }
    }
  }
}
