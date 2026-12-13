//
//  MCPPeer.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport
import MCP
import System

private let log = AppLogger.logger(category: "MCPPeer")

actor MCPPeer {
  struct Settings: Decodable, Sendable {
    let command: String?
    let args: [String]?
    let environment: [String]?
    let url: URL?
    let tools: [String]?
  }

  struct Session: Sendable {
    let client: Client
    let child: Process?
    let input: FileHandle?
    let output: FileHandle?

    func close() async {
      await client.disconnect()
      do {
        try input?.close()
        try output?.close()
      } catch {
        log.error("mcp.close_failed")
      }
      if let child, child.isRunning { child.terminate() }
    }
  }

  enum Failure: Error {
    case invalidConfiguration
    case invalidPage
    case missingEnvironment
    case unknownTool
  }

  let name: String
  let transport: String
  private let settings: Settings
  private var pending: Task<Session, Error>?
  private var sessionID = UUID()

  init(name: String, settings: Settings) throws {
    guard !name.isEmpty, !name.contains("__"),
      name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "_-".contains($0)) })
    else { throw Failure.invalidConfiguration }
    switch (settings.command, settings.url) {
    case (let command?, nil) where command.hasPrefix("/"):
      transport = "stdio"
    case (nil, let endpoint?) where ["http", "https"].contains(endpoint.scheme):
      guard endpoint.host != nil, endpoint.user == nil, endpoint.password == nil,
        settings.args == nil, settings.environment == nil
      else { throw Failure.invalidConfiguration }
      transport = "streamable-http"
    default:
      throw Failure.invalidConfiguration
    }
    self.name = name
    self.settings = settings
  }

  private func connect() async throws -> Session {
    let connectionSeconds = 15
    let requestSeconds = 60
    let options = Client.Configuration(
      connectTimeout: .seconds(connectionSeconds),
      requestTimeout: RequestTimeout(.seconds(requestSeconds)))
    let client = Client(name: "lmd", version: "0.1.0", configuration: options)
    if let endpoint = settings.url {
      let session = Session(client: client, child: nil, input: nil, output: nil)
      return try await start(session, using: HTTPClientTransport(endpoint: endpoint))
    }
    guard let command = settings.command else { throw Failure.invalidConfiguration }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: command)
    process.arguments = settings.args ?? []
    let source = ProcessInfo.processInfo.environment
    var environment = source.filter { ["HOME", "PATH", "TMPDIR", "LANG"].contains($0.key) }
    for key in settings.environment ?? [] {
      guard let value = source[key] else { throw Failure.missingEnvironment }
      environment[key] = value
    }
    process.environment = environment
    let input = Pipe()
    let output = Pipe()
    process.standardInput = input
    process.standardOutput = output
    process.standardError = FileHandle.nullDevice
    try process.run()
    log.info("mcp.started pid=\(process.processIdentifier, privacy: .public)")
    let writer = input.fileHandleForWriting
    let reader = output.fileHandleForReading
    let session = Session(client: client, child: process, input: writer, output: reader)
    let channel = StdioTransport(
      input: FileDescriptor(rawValue: reader.fileDescriptor),
      output: FileDescriptor(rawValue: writer.fileDescriptor))
    return try await start(session, using: channel)
  }

  private func start(_ session: Session, using channel: any Transport) async throws -> Session {
    do {
      _ = try await session.client.connect(transport: channel)
      log.notice("mcp.connected server=\(self.name, privacy: .public)")
      return session
    } catch {
      await session.close()
      throw error
    }
  }

  private func connection() async throws -> Session {
    if let pending { return try await pending.value }
    let id = UUID()
    sessionID = id
    let task = Task { try await connect() }
    pending = task
    do {
      return try await task.value
    } catch {
      if sessionID == id { pending = nil }
      log.error("mcp.connect_failed server=\(self.name, privacy: .public)")
      throw error
    }
  }

  func close() async {
    guard let active = pending else { return }
    sessionID = UUID()
    pending = nil
    active.cancel()
    if case .success(let current) = await active.result {
      await current.close()
    }
  }

  private func list(on client: Client) async throws -> [MCPToolCatalog.Definition] {
    var definitions: [MCPToolCatalog.Definition] = []
    var cursor: String?
    var seen = Set<String>()
    repeat {
      let page = try await client.listTools(cursor: cursor)
      for tool in page.tools where settings.tools?.contains(tool.name) != false {
        let definition = try MCPToolCatalog.Definition(
          server: name,
          name: tool.name,
          description: tool.description ?? "",
          schema: JSONEncoder().encode(tool.inputSchema)
        )
        definitions.append(definition)
      }
      cursor = page.nextCursor
      if let cursor, !seen.insert(cursor).inserted { throw Failure.invalidPage }
    } while cursor != nil
    return try MCPToolCatalog(definitions).tools
  }

  func tools() async throws -> [MCPToolCatalog.Definition] {
    let session = try await connection()
    let id = sessionID
    do {
      return try await list(on: session.client)
    } catch {
      if sessionID == id { await close() }
      throw error
    }
  }

  func call(_ qualifiedName: String, arguments: [String: Value]) async throws -> CallTool.Result {
    let session = try await connection()
    let id = sessionID
    do {
      let available = try await list(on: session.client)
      guard available.contains(where: { $0.name == qualifiedName }) else {
        throw Failure.unknownTool
      }
      let key = String(qualifiedName.dropFirst(name.count + "__".count))
      return try await session.client.callTool(name: key, arguments: arguments)
    } catch Failure.unknownTool {
      throw Failure.unknownTool
    } catch {
      // A failed transport cannot establish whether a tool ran. Never replay the call.
      if sessionID == id { await close() }
      throw error
    }
  }
}
