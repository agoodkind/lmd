//
//  MCPToolCatalog.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "MCPToolCatalog")

public struct MCPToolCatalog: Sendable {
  public struct Definition: Codable, Sendable {
    public let name: String
    public let description: String
    public let server: String
    public let parameters: JSONValue

    public init(server: String, name: String, description: String, schema: Data) throws {
      self.name = server + "__" + name
      self.description = description
      self.server = server
      parameters = try JSONDecoder().decode(JSONValue.self, from: schema)
      let maximumLength = 64
      guard case .object = parameters, self.name.utf8.count <= maximumLength,
        !name.isEmpty, !server.isEmpty,
        self.name.utf8.allSatisfy({ Self.permitted.contains($0) })
      else { throw Failure.invalidDefinition }
    }

    private static let permitted = Set(
      "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-".utf8)

    var function: JSONValue {
      .object([
        "type": .string("function"),
        "function": .object([
          "name": .string(name), "description": .string(description), "parameters": parameters,
        ]),
      ])
    }
  }

  public enum Failure: Error {
    case duplicate
    case invalidDefinition
    case invalidRequest
  }

  public let tools: [Definition]

  public init(_ tools: [Definition]) throws {
    guard Set(tools.map(\.name)).count == tools.count else { throw Failure.duplicate }
    self.tools = tools.sorted { $0.name < $1.name }
  }

  public func applying(to body: Data) throws -> Data {
    guard !tools.isEmpty else { return body }
    var fields = try JSONDecoder().decode([String: JSONValue].self, from: body)
    if fields["tool_choice"] == .string("none") || fields["structured_outputs"] != nil
      || fields["guided_grammar"] != nil
    {
      return body
    }
    if case .object(let format) = fields["response_format"], format["type"] != .string("text") {
      return body
    }
    guard case .array(let existing) = fields["tools"] ?? .array([]) else {
      throw Failure.invalidRequest
    }
    let names = Set(existing.compactMap(Self.name))
    let additions = tools.filter { !names.contains($0.name) }
    if additions.isEmpty { return body }
    fields["tools"] = .array(existing + additions.map(\.function))
    log.debug("mcp.tools_added count=\(additions.count, privacy: .public)")
    return try JSONEncoder().encode(fields)
  }

  private static func name(of tool: JSONValue) -> String? {
    guard case .object(let fields) = tool, case .object(let function) = fields["function"],
      case .string(let name) = function["name"]
    else { return nil }
    return name
  }
}
