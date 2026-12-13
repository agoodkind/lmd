//
//  MCPGateway.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import LMDServeSupport
import MCP
import SwiftLMControl

private let log = AppLogger.logger(category: "MCPGateway")
private let signposter = AppLogger.signposter()

struct MCPGateway: Sendable {
  private struct Configuration: Decodable {
    let apiKeyFile: String
    let mcpServers: [String: MCPPeer.Settings]
    let exposeTools: Bool
  }

  private struct ToolList: Encodable {
    let tools: [MCPToolCatalog.Definition]
    let count: Int
  }

  private struct Server: Encodable {
    let name: String
    let transport: String
    let state: String
    let toolsCount: Int
    let error: String?

    enum CodingKeys: String, CodingKey {
      case error
      case name
      case state
      case toolsCount = "tools_count"
      case transport
    }
  }

  private struct Execution: Decodable {
    let toolName: String?
    let tool: String?
    let arguments: [String: Value]?

    enum CodingKeys: String, CodingKey {
      case arguments
      case tool
      case toolName = "tool_name"
    }
  }

  private struct Reply: Encodable {
    let toolName: String
    let content: [Tool.Content]
    let isError: Bool
    let structuredContent: Value?

    enum CodingKeys: String, CodingKey {
      case content
      case isError = "is_error"
      case structuredContent = "structured_content"
      case toolName = "tool_name"
    }
  }

  private let peers: [MCPPeer]
  private let authorization: String
  private let exposeTools: Bool

  private init(_ config: Configuration) throws {
    guard config.apiKeyFile.hasPrefix("/"), !config.mcpServers.isEmpty else {
      throw MCPPeer.Failure.invalidConfiguration
    }
    let key = try String(contentsOfFile: config.apiKeyFile, encoding: .utf8)
      .trimmingCharacters(in: .whitespacesAndNewlines)
    guard !key.isEmpty, !key.contains(where: \.isWhitespace) else {
      throw MCPPeer.Failure.invalidConfiguration
    }
    authorization = "Bearer " + key
    exposeTools = config.exposeTools
    peers = try config.mcpServers.sorted { $0.key < $1.key }.map { item in
      try MCPPeer(name: item.key, settings: item.value)
    }
    let count = peers.count
    log.notice("mcp.configured servers=\(count, privacy: .public)")
  }

  static func load(directory: String) throws -> MCPGateway? {
    let file = URL(fileURLWithPath: directory).appendingPathComponent("mcp.json")
    let data: Data
    do {
      data = try Data(contentsOf: file)
    } catch CocoaError.fileReadNoSuchFile {
      log.debug("mcp.disabled")
      return nil
    }
    do {
      return try MCPGateway(JSONDecoder().decode(Configuration.self, from: data))
    } catch {
      throw BrokerError(
        kind: .notConfigured,
        message: "Check MCP server definitions and apiKeyFile in \(file.path).")
    }
  }

  func shutdown() async {
    for peer in peers { await peer.close() }
    log.info("mcp.closed")
  }

  private func authorized(_ request: Request) -> Bool {
    request.headers[.authorization] == authorization
  }

  private func catalog() async throws -> MCPToolCatalog {
    var tools: [MCPToolCatalog.Definition] = []
    for peer in peers { tools += try await peer.tools() }
    return try MCPToolCatalog(tools)
  }

  func applying(to ingress: ParsedChatIngress, request: Request) async throws -> ParsedChatIngress {
    guard exposeTools, authorized(request), !ingress.mediaInspection.containsVideo else {
      return ingress
    }
    switch ingress.endpoint {
    case .applyTemplate, .chatCompletions, .countTokens:
      guard ingress.json["tool_choice"] as? String != "none",
        ingress.json["response_format"] == nil, ingress.json["structured_outputs"] == nil,
        ingress.json["guided_grammar"] == nil
      else { return ingress }
      let tools = try await catalog()
      let body = try tools.applying(to: ingress.bodyData)
      return try parseChatIngress(endpoint: ingress.endpoint, bodyData: body)
    default:
      return ingress
    }
  }

  private func status() async -> [Server] {
    var results: [Server] = []
    for peer in peers {
      do {
        let count = try await peer.tools().count
        results.append(
          Server(
            name: peer.name,
            transport: peer.transport,
            state: "connected",
            toolsCount: count,
            error: nil))
      } catch {
        log.error("mcp.discovery_failed server=\(peer.name, privacy: .public)")
        results.append(
          Server(
            name: peer.name,
            transport: peer.transport,
            state: "error",
            toolsCount: 0,
            error: "Tool discovery failed."))
      }
    }
    return results
  }

  private func execute(_ data: Data) async throws -> Reply {
    let call = try JSONDecoder().decode(Execution.self, from: data)
    guard let name = call.toolName ?? call.tool, call.toolName == nil || call.tool == nil,
      let peer = peers.first(where: { name.hasPrefix($0.name + "__") })
    else { throw MCPPeer.Failure.unknownTool }
    let result = try await peer.call(name, arguments: call.arguments ?? [:])
    log.notice(
      "mcp.executed server=\(peer.name, privacy: .public) failed=\(result.isError, privacy: .public)"
    )
    return Reply(
      toolName: name,
      content: result.content,
      isError: result.isError,
      structuredContent: result.structuredContent)
  }

  private func respond(_ request: Request) async -> Response {
    guard authorized(request) else {
      return errorResponse(
        status: .unauthorized, message: "Supply the MCP bearer token.", type: "unauthorized")
    }
    let span = signposter.beginInterval("mcp.request", id: signposter.makeSignpostID())
    defer { signposter.endInterval("mcp.request", span) }
    do {
      let data: Data
      let encoder = JSONEncoder()
      if request.method == .post {
        let limit = 1_048_576
        let buffer = try await request.body.collect(upTo: limit)
        let result = try await execute(Data(buffer: buffer))
        data = try encoder.encode(result)
      } else if request.uri.path == "/v1/mcp/servers" {
        data = try encoder.encode(["servers": await status()])
      } else {
        let tools = try await catalog().tools
        data = try encoder.encode(ToolList(tools: tools, count: tools.count))
      }
      return Response(
        status: .ok,
        headers: [.contentType: "application/json", .cacheControl: "no-store"],
        body: .init(byteBuffer: ByteBuffer(data: data)))
    } catch MCPPeer.Failure.unknownTool {
      return errorResponse(
        status: .notFound, message: "Select a listed MCP tool.", type: "unknown_tool")
    } catch is DecodingError {
      return errorResponse(
        status: .badRequest,
        message: "Provide tool_name and an arguments object.",
        type: "invalid_request_error")
    } catch {
      log.error("mcp.request_failed")
      return errorResponse(
        status: .badGateway, message: "The MCP server did not answer.", type: "mcp_error")
    }
  }

  func register(on router: Router<BasicRequestContext>) {
    router.get("/v1/mcp/servers") { request, _ async -> Response in await respond(request) }
    router.get("/v1/mcp/tools") { request, _ async -> Response in await respond(request) }
    router.post("/v1/mcp/execute") { request, _ async -> Response in await respond(request) }
  }
}
