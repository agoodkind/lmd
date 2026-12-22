//
//  DeepSeekV41ToolCallParser.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation

struct DeepSeekV41ToolCallParser: ToolCallParser {
  let startTag: String? = "<｜DSML｜ calls>"
  let endTag: String? = "</｜DSML｜ calls>"

  func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
    let calls = parseFrame(content, tools: tools)
    return calls.count == 1 ? calls.first : nil
  }

  func parseEOS(_ content: String, tools: [[String: any Sendable]]?) -> [ToolCall] {
    parseFrame(content, tools: tools)
  }

  func parseFrame(_ content: String, tools _: [[String: any Sendable]]?) -> [ToolCall] {
    let scanner = Scanner(string: content)
    scanner.charactersToBeSkipped = nil
    scanner.caseSensitive = true
    func take(_ token: String) -> Bool { scanner.scanString(token) != nil }
    func space() { _ = scanner.scanCharacters(from: .whitespacesAndNewlines) }
    func name() -> String? {
      guard let value = scanner.scanUpToString("\""), !value.isEmpty,
        !value.contains(where: { $0.isNewline || $0 == "<" || $0 == ">" }),
        take("\"")
      else { return nil }
      return value
    }

    guard let startTag, let endTag, take(startTag) else { return [] }
    var calls: [ToolCall] = []
    space()
    while take("<｜DSML｜ invoke name=\"") {
      guard let function = name(), take(">") else { return [] }
      var arguments: [String: JSONValue] = [:]
      space()
      while take("<｜DSML｜ parameter name=\"") {
        guard let key = name(), arguments[key] == nil, take(" string=\"") else { return [] }
        let literal = take("true\">")
        guard literal || take("false\">") else { return [] }
        let close = "</｜DSML｜ parameter>"
        let raw = scanner.scanUpToString(close) ?? ""
        guard take(close), !raw.contains("｜DSML｜") else { return [] }
        guard let value = argument(raw, literal: literal) else { return [] }
        arguments[key] = value
        space()
      }
      guard take("</｜DSML｜ invoke>") else { return [] }
      calls.append(ToolCall(function: .init(name: function, arguments: arguments)))
      space()
    }
    guard take(endTag), scanner.isAtEnd else { return [] }
    return calls
  }

  private func argument(_ raw: String, literal: Bool) -> JSONValue? {
    if literal { return .string(raw) }
    do {
      return try JSONDecoder().decode(JSONValue.self, from: Data(raw.utf8))
    } catch {
      return nil
    }
  }
}
