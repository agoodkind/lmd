//
//  ChatConstraint.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXGuidedGeneration
import MLXLMCommon

private let log = AppLogger.logger(category: "ChatConstraint")

/// Bind each tool's name to its own parameter grammar before decoding.
enum ChatConstraint: Sendable {
  case call(format: JSONValue, names: Set<String>)
  case grammar(String)
  case schema(String)
  case text(JSONValue)

  typealias Field = ChatCompletionRequest.CodingKeys

  static func invalid(_ field: Field, _ message: String) -> DecodingError {
    .dataCorrupted(.init(codingPath: [field], debugDescription: message))
  }

  var callsTool: Bool {
    if case .call = self { return true }
    return false
  }

  static func select(_ request: ChatCompletionRequest) throws -> Self? {
    var result: Self?
    if let schema = try request.responseFormat?.grammarSchema() {
      result = .schema(schema)
    }
    if let grammar = request.guidedGrammar {
      guard result == nil, !grammar.isEmpty, !grammar.contains("\0") else {
        throw invalid(.guidedGrammar, "Provide one nonempty grammar without a response format.")
      }
      result = .grammar(grammar)
    }
    if let options = request.structuredOutputs {
      guard result == nil, options.count == 1, let (type, value) = options.first else {
        throw invalid(.structuredOutputs, "Provide exactly one output constraint.")
      }
      result = try structured(type, value)
    }
    switch request.toolChoice {
    case nil, .auto, .noTools:
      if result != nil, request.activeTools?.isEmpty == false {
        throw invalid(.toolChoice, "Choose either tool calling or structured output.")
      }
    case .required, .function:
      guard result == nil else {
        throw invalid(.toolChoice, "A required function call cannot use another output format.")
      }
      result = try required(request)
    }
    return result
  }

  private static func literal(_ value: String) -> JSONValue {
    .object(["type": .string("const_string"), "value": .string(value)])
  }

  private static func alternatives(_ values: [JSONValue]) -> JSONValue {
    .object(["type": .string("or"), "elements": .array(values)])
  }

  private static func structured(_ type: String, _ value: JSONValue) throws -> Self {
    switch (type, value) {
    case ("json", .object(let schema)):
      try ResponseFormat.validate(value)
      return .schema(try Self.encodedText(schema))
    case ("regex", .string(let pattern)) where !pattern.isEmpty && !pattern.contains("\0"):
      return .text(.object(["type": .string("regex"), "pattern": .string(pattern)]))
    case ("grammar", .string(let grammar)) where !grammar.isEmpty && !grammar.contains("\0"):
      return .grammar(grammar)
    case ("choice", .array(let options)) where !options.isEmpty:
      return .text(
        alternatives(
          try options.map { item in
            guard case .string(let text) = item, !text.isEmpty, !text.contains("\0") else {
              throw invalid(.structuredOutputs, "Each choice must be a nonempty string.")
            }
            return literal(text)
          }))
    default:
      throw invalid(.structuredOutputs, "Provide a JSON schema, regex, grammar or list of choices.")
    }
  }

  // The MCP SDK publishes Draft 7 schemas. Only change the grammar copy.
  // Keep the advertised tool definitions intact for the template and client.
  private static let integerChoiceLimit = 1_024

  private static func toolGrammar(_ input: JSONValue, remaining: inout Int) throws -> JSONValue {
    guard case .object(var schema) = input else { return input }
    try consumeDialect(&schema)
    if schema["minimum"] != nil || schema["maximum"] != nil {
      // XGrammar can admit 121 for 110...120. Compile bounded integer choices
      // exactly and limit expansion across the entire tool list.
      return try boundedInteger(schema, remaining: &remaining)
    }
    let initial = remaining
    if case .object(let fields) = schema["properties"] {
      schema["properties"] = .object(
        try fields.mapValues { try toolGrammar($0, remaining: &remaining) })
    }
    for key in ["items", "additionalProperties"] {
      if let child = schema[key] {
        schema[key] = try toolGrammar(child, remaining: &remaining)
      }
    }
    // XGrammar handles references and alternatives before sibling properties.
    let hasBoundedProperties = remaining < initial
    if case .array(let options) = schema["anyOf"] {
      guard !hasBoundedProperties else {
        throw invalid(.tools, "Place integer bounds inside each anyOf alternative.")
      }
      schema["anyOf"] = .array(try options.map { try toolGrammar($0, remaining: &remaining) })
    }
    if remaining < initial, schema["$ref"] != nil || schema["enum"] != nil || schema["const"] != nil
    {
      throw invalid(.tools, "Separate integer bounds from competing schema constraints.")
    }
    for key in ["$defs", "definitions"] {
      if case .object(let fields) = schema[key] {
        schema[key] = .object(try fields.mapValues { try toolGrammar($0, remaining: &remaining) })
      }
    }
    return .object(schema)
  }

  private static func consumeDialect(_ schema: inout [String: JSONValue]) throws {
    if let dialect = schema.removeValue(forKey: "$schema") {
      guard case .string(let uri) = dialect,
        [
          "http://json-schema.org/draft-07/schema#", "https://json-schema.org/draft-07/schema#",
          "https://json-schema.org/draft/2019-09/schema",
          "https://json-schema.org/draft/2020-12/schema",
        ].contains(uri)
      else {
        throw invalid(.tools, "Use a supported JSON Schema dialect for function arguments.")
      }
    }
  }

  private static func boundedInteger(_ schema: [String: JSONValue], remaining: inout Int) throws
    -> JSONValue
  {
    guard schema["type"] == .string("integer"),
      case .int(let lower) = schema["minimum"], case .int(let upper) = schema["maximum"],
      schema.keys.allSatisfy(["type", "title", "description", "minimum", "maximum"].contains),
      lower <= upper
    else {
      throw invalid(
        .tools, "Use ordered integer minimum and maximum bounds without other constraints.")
    }
    let (width, overflow) = upper.subtractingReportingOverflow(lower)
    guard !overflow, width < remaining else {
      throw invalid(
        .tools, "Limit bounded integer arguments to \(integerChoiceLimit) combined choices.")
    }
    remaining -= width + 1
    return .object(["enum": .array((lower...upper).map(JSONValue.int))])
  }

  private static func encodedText<Value: Encodable>(_ value: Value) throws -> String {
    let data = try JSONEncoder().encode(value)
    guard let text = String(data: data, encoding: .utf8) else {
      throw invalid(.structuredOutputs, "Provide a UTF-8 output constraint.")
    }
    return text
  }

  private static func required(_ request: ChatCompletionRequest) throws -> Self {
    guard let tools = request.activeTools, !tools.isEmpty else {
      throw invalid(.toolChoice, "Provide a matching function in tools.")
    }
    var names = Set<String>()
    var formats = [JSONValue]()
    var remainingChoices = integerChoiceLimit
    for tool in tools {
      let name = tool.function.name
      guard tool.type == "function", !name.isEmpty, names.insert(name).inserted else {
        throw invalid(.tools, "Provide unique, nonempty function names.")
      }
      var schema: [String: JSONValue]
      if let parameters = tool.function.parameters, !parameters.isEmpty {
        let data = try JSONSerialization.data(withJSONObject: parameters.mapValues(\.value))
        schema = try JSONDecoder().decode([String: JSONValue].self, from: data)
        guard schema["type"] == nil || schema["type"] == .string("object") else {
          throw invalid(.tools, "Function arguments must use an object schema.")
        }
        schema["type"] = .string("object")
      } else {
        schema = [
          "type": .string("object"), "properties": .object([:]),
          "additionalProperties": .bool(false),
        ]
      }
      let grammar = try toolGrammar(.object(schema), remaining: &remainingChoices)
      do {
        try ResponseFormat.validate(grammar)
      } catch DecodingError.dataCorrupted(let context) {
        throw invalid(.tools, context.debugDescription)
      }
      let key = try Self.encodedText(name)
      let args: JSONValue = .object(["type": .string("json_schema"), "json_schema": grammar])
      let start = literal("{\"name\":\(key),\"arguments\":")
      formats.append(
        .object([
          "type": .string("sequence"),
          "elements": .array([start, args, literal("}")]),
        ]))
    }
    return .call(format: alternatives(formats), names: names)
  }

  func compile(_ vocabulary: GrammarTokenizer) throws -> GrammarConstraint {
    do {
      switch self {
      case .schema(let schema):
        return try GrammarConstraint(tokenizer: vocabulary, jsonSchema: schema)
      case .grammar(let rules):
        return try GrammarConstraint(tokenizer: vocabulary, grammar: rules)
      case .text(let format), .call(let format, _):
        let tag = try Self.encodedText(["format": format])
        return try GrammarConstraint(
          tokenizer: vocabulary,
          structuralTag: tag)
      }
    } catch {
      throw Self.invalid(
        callsTool ? .tools : .structuredOutputs,
        "XGrammar could not compile the requested constraint.")
    }
  }

  func finish(_ text: String) throws -> ToolCallResponse? {
    switch self {
    case .call(_, let names):
      let fields = try JSONDecoder().decode([String: JSONValue].self, from: Data(text.utf8))
      guard case .string(let name) = fields["name"], names.contains(name),
        case .object(let args) = fields["arguments"]
      else {
        throw Self.invalid(.toolChoice, "The model did not produce a complete function call.")
      }
      let arguments = try Self.encodedText(args)
      return ToolCallResponse(
        id: "call_\(UUID().uuidString)",
        type: "function",
        function: ToolCallFunction(name: name, arguments: arguments))
    case .schema:
      _ = try JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
    case .grammar, .text:
      break
    }
    return nil
  }
}

// MARK: - ChatCompletionRequest

extension ChatCompletionRequest {
  var selectedName: String? {
    guard case .function(let name) = toolChoice else { return nil }
    return name
  }

  var maximumCalls: Int {
    if toolChoice == .noTools { return 0 }
    return parallelToolCalls == false ? 1 : .max
  }

  var activeTools: [ToolDef]? {
    if toolChoice == .noTools { return nil }
    if let selectedName { return tools?.filter { $0.function.name == selectedName } }
    return tools
  }
}
