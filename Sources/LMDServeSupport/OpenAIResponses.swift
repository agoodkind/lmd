//
//  OpenAIResponses.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "OpenAIResponses")

public actor OpenAIResponses {
  typealias Fields = [String: JSONValue]
  typealias Completion = AnthropicMessages.Completion

  public struct Prepared: Sendable {
    public let model: String
    public let chatBody: Data
    let id: String
    let history: [JSONValue]
    let toolNames: [String: ToolName]
    let attributes: Fields
    let store: Bool
    let encryption: ResponseReasoning?
  }

  public struct StoreStatus: Encodable, Sendable {
    public let entries: Int
    /// Serialized response bodies and conversation histories currently in memory.
    public let bytes: Int
    public let evictions: Int
    public let hits: Int
    public let misses: Int
  }

  enum Failure: Error {
    case invalid(String)
    case notFound
    case tooLarge
    case backend
    case keyUnavailable
  }

  private struct Stored {
    let id: String
    let model: String
    let body: Data
    let history: Data

    var byteCount: Int { body.count + history.count }
  }

  private let reasoningKey: ResponseReasoning.KeySource
  private let capacity: Int
  private let byteLimit: Int
  private var stored: [Stored] = []
  private var retainedBytes = 0
  private var evictions = 0
  private var hits = 0
  private var misses = 0

  @preconcurrency
  public init(capacity: Int = 128, reasoningKey: (@Sendable () throws -> SymmetricKey)? = nil) {
    let defaultByteLimit = 33_554_432
    self.init(capacity: capacity, byteLimit: defaultByteLimit, reasoningKey: reasoningKey)
  }

  init(capacity: Int, byteLimit: Int, reasoningKey: ResponseReasoning.KeySource? = nil) {
    self.reasoningKey = reasoningKey ?? ResponseReasoning.ephemeralKey()
    self.capacity = capacity
    self.byteLimit = byteLimit
  }

  public func storeStatus() -> StoreStatus {
    StoreStatus(
      entries: stored.count,
      bytes: retainedBytes,
      evictions: evictions,
      hits: hits,
      misses: misses)
  }

  private func read(_ id: String) -> Stored? {
    guard let index = stored.firstIndex(where: { $0.id == id }) else {
      misses += 1
      log.debug("responses.missed")
      return nil
    }
    let entry = stored.remove(at: index)
    stored.append(entry)
    hits += 1
    log.debug("responses.hit")
    return entry
  }

  private func remove(at index: Int) {
    retainedBytes -= stored.remove(at: index).byteCount
  }

  nonisolated public func serve(
    _ data: Data, route: (Data) async throws -> BackendChatResult
  ) async throws -> BackendChatResult {
    let prepared: Prepared
    do {
      prepared = try await prepare(data)
    } catch {
      return Self.error(error)
    }
    do {
      let result = try await route(prepared.chatBody)
      return await response(result, for: prepared)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      log.error(
        "responses.host_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      return Self.error(Failure.backend)
    }
  }

  public func prepare(_ data: Data) throws -> Prepared {
    let fields = try JSONDecoder().decode(Fields.self, from: data)
    var previous: Stored?
    if let id = fields["previous_response_id"], id != .null {
      guard case .string(let value) = id else {
        throw Failure.invalid("Provide a string previous_response_id.")
      }
      previous = read(value)
      guard previous != nil else { throw Failure.notFound }
    }
    let inheritedModel = previous.map { JSONValue.string($0.model) }
    guard case .string(let model) = fields["model"] ?? inheritedModel,
      !model.isEmpty
    else { throw Failure.invalid("Provide a model or a stored previous_response_id.") }
    guard case .bool(let store) = fields["store"] ?? .bool(true) else {
      throw Failure.invalid("Set store to true or false.")
    }

    var history: [JSONValue] = []
    if let previous {
      history = try JSONDecoder().decode([JSONValue].self, from: previous.history)
    }
    let cipher = ResponseReasoning(model: model, key: reasoningKey)
    let encrypted = try ResponseReasoning.requested(fields, store: store)
    history.append(contentsOf: try Self.messages(fields["input"], cipher: cipher))
    var tools = try Tools(fields, history: history)
    let translated = try tools.chatHistory(history)
    let body = try Self.chatBody(
      fields, model: model, history: translated, tools: tools)
    let id = "resp_\(UUID().uuidString)"
    var attributes: Fields = [
      "id": .string(id), "object": .string("response"), "model": .string(model),
      "created_at": .int(Int(Date().timeIntervalSince1970)), "store": .bool(store),
      "previous_response_id": fields["previous_response_id"] ?? .null,
      "instructions": fields["instructions"] ?? .null,
      "max_output_tokens": fields["max_output_tokens"] ?? .null,
      "metadata": fields["metadata"] ?? .object([:]), "tools": fields["tools"] ?? .array([]),
      "tool_choice": fields["tool_choice"] ?? .string("auto"),
      "error": .null, "incomplete_details": .null, "usage": .null,
      "status": .string("in_progress"), "output": .array([]),
    ]
    attributes["temperature"] = fields["temperature"]
    attributes["top_p"] = fields["top_p"]
    attributes["reasoning"] = fields["reasoning"]
    return Prepared(
      model: model,
      chatBody: body,
      id: id,
      history: history,
      toolNames: tools.originals,
      attributes: attributes,
      store: store,
      encryption: encrypted ? cipher : nil
    )
  }

  public func response(_ result: BackendChatResult, for request: Prepared) -> BackendChatResult {
    let success = 200..<300
    switch result {
    case let .buffered(status, _, body):
      guard success.contains(status) else { return result }
      do {
        var output = ResponseOutput(request: request)
        try output.append(Completion.decode(body))
        let fields = try output.finalize(request)
        let data = try save(fields, request: request, assistant: output.assistant)
        return Self.json(data)
      } catch {
        log.error("responses.conversion_failed")
        return Self.error(error is Failure ? error : Failure.backend)
      }
    case let .streaming(status, _, source, _, lifetime):
      guard success.contains(status) else { return result }
      return .streaming(
        statusCode: status,
        contentType: "text/event-stream",
        events: ResponsesStream.convert(source, request: request, storage: self),
        appendDoneFrame: false,
        lifetimeToken: lifetime
      )
    }
  }

  func save(_ fields: Fields, request: Prepared, assistant: JSONValue) throws -> Data {
    let data = try JSONEncoder().encode(fields)
    guard request.store else { return data }
    let entry = Stored(
      id: request.id,
      model: request.model,
      body: data,
      history: try JSONEncoder().encode(request.history + [assistant])
    )
    guard capacity > 0, entry.byteCount <= byteLimit else { throw Failure.tooLarge }
    if let index = stored.firstIndex(where: { $0.id == entry.id }) {
      remove(at: index)
    }
    while stored.count >= capacity || retainedBytes > byteLimit - entry.byteCount {
      remove(at: 0)
      evictions += 1
      log.debug("responses.evicted")
    }
    stored.append(entry)
    retainedBytes += entry.byteCount
    log.debug("responses.stored count=\(self.stored.count, privacy: .public)")
    return data
  }

  public func retrieve(_ id: String) -> BackendChatResult {
    guard let entry = read(id) else {
      return Self.error(Failure.notFound)
    }
    return Self.json(entry.body)
  }

  public func delete(_ id: String) -> BackendChatResult {
    guard let index = stored.firstIndex(where: { $0.id == id }) else {
      return Self.error(Failure.notFound)
    }
    let fields: Fields = [
      "id": .string(id), "object": .string("response.deleted"), "deleted": .bool(true),
    ]
    do {
      let body = try JSONEncoder().encode(fields)
      remove(at: index)
      log.debug("responses.deleted")
      return Self.json(body)
    } catch {
      log.error("responses.deletion_failed")
      return Self.error(Failure.backend)
    }
  }

  private static func json(_ data: Data) -> BackendChatResult {
    let ok = 200
    return .buffered(statusCode: ok, contentType: "application/json", body: data)
  }

  public static func error(_ error: Error) -> BackendChatResult {
    let badRequest = 400
    let notFound = 404
    let tooLarge = 413
    let badGateway = 502
    let invalid = "invalid_request_error"
    switch error {
    case Failure.notFound:
      return backendErrorResult(
        statusCode: notFound, message: "Cannot find the stored response.", type: invalid)
    case Failure.tooLarge:
      return backendErrorResult(
        statusCode: tooLarge, message: "The response exceeds the storage limit.", type: invalid)
    case Failure.keyUnavailable:
      let unavailable = 503
      return backendErrorResult(
        statusCode: unavailable,
        message: "Restore the 32-byte reasoning.key file with owner-only read and write access.",
        type: "server_error")
    case Failure.backend:
      return backendErrorResult(
        statusCode: badGateway, message: "Invalid chat completion.", type: "server_error")
    case Failure.invalid(let message):
      return backendErrorResult(statusCode: badRequest, message: message, type: invalid)
    default:
      return backendErrorResult(
        statusCode: badRequest, message: "Provide a valid Responses request.", type: invalid)
    }
  }
}
