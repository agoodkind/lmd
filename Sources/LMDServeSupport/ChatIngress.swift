//
//  ChatIngress.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import MLXLMCommon
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ChatIngress")

public enum OpenAIChatEndpoint: String, Sendable, CaseIterable {
  case applyTemplate = "/apply-template"
  case chatCompletions = "/v1/chat/completions"
  case completions = "/v1/completions"
  case countTokens = "/v1/chat/completions/count_tokens"
  case detokenize = "/detokenize"
  case judgments = "/v1/judgments"
  case rerank = "/v1/rerank"
  case systemOne = "/v1/systemone"
  case tokenize = "/tokenize"

  public var path: String { rawValue }

  public var generatesText: Bool {
    self == .chatCompletions || self == .completions
  }
}

public struct ParsedChatIngress: @unchecked Sendable {
  public let endpoint: OpenAIChatEndpoint
  public let bodyData: Data
  public let json: [String: Any]
  public let modelID: String
  public let wantsStream: Bool
  public let mediaInspection: ChatMediaInspection

  public init(
    endpoint: OpenAIChatEndpoint,
    bodyData: Data,
    json: [String: Any],
    modelID: String,
    wantsStream: Bool,
    mediaInspection: ChatMediaInspection
  ) {
    self.endpoint = endpoint
    self.bodyData = bodyData
    self.json = json
    self.modelID = modelID
    self.wantsStream = wantsStream
    self.mediaInspection = mediaInspection
  }

  public func applying(_ profile: ModelProfile) throws -> ParsedChatIngress {
    switch endpoint {
    case .chatCompletions, .completions, .countTokens, .applyTemplate:
      let body = try profile.applying(to: bodyData)
      return try parseChatIngress(endpoint: endpoint, bodyData: body)
    case .judgments, .rerank, .systemOne, .tokenize, .detokenize:
      // Only model lookup needs the base ID. Scoring and tokenization use the caller's fields.
      return ParsedChatIngress(
        endpoint: endpoint,
        bodyData: bodyData,
        json: json,
        modelID: profile.modelID,
        wantsStream: wantsStream,
        mediaInspection: mediaInspection
      )
    }
  }
}

public struct PreparedChatRequest: @unchecked Sendable {
  public let endpoint: OpenAIChatEndpoint
  public let bodyData: Data
  public let json: [String: Any]
  public let model: ModelDescriptor
  public let wantsStream: Bool
  public let mediaInspection: ChatMediaInspection

  public init(
    endpoint: OpenAIChatEndpoint,
    bodyData: Data,
    json: [String: Any],
    model: ModelDescriptor,
    wantsStream: Bool,
    mediaInspection: ChatMediaInspection
  ) {
    self.endpoint = endpoint
    self.bodyData = bodyData
    self.json = json
    self.model = model
    self.wantsStream = wantsStream
    self.mediaInspection = mediaInspection
  }
}

public enum ChatIngressError: Error, Equatable, CustomStringConvertible {
  case invalidJSON
  case missingModel
  case invalidVideo(OpenAIVideoParseError)

  public var description: String {
    switch self {
    case .invalidJSON, .missingModel:
      return "missing `model` field"
    case .invalidVideo(let error):
      return error.description
    }
  }
}

public enum ChatDispatchFailure: Error, Equatable, CustomStringConvertible {
  case embeddingModel
  case unsupportedVideoAudio
  case unsupportedVideoInput
  case unsupportedVideoEndpoint

  public var description: String {
    switch self {
    case .embeddingModel:
      return "model is an embedding model; use POST /v1/embeddings"
    case .unsupportedVideoAudio:
      return "Choose a model that supports audio with video."
    case .unsupportedVideoInput:
      return "model does not support video input"
    case .unsupportedVideoEndpoint:
      return "video input is supported only on POST /v1/chat/completions"
    }
  }
}

public enum ChatDispatchTarget: Sendable, Equatable {
  case mlxVideo
  case swiftLMProxy
  case failure(ChatDispatchFailure)
}

public struct ChatDispatchRule: Sendable {
  public let name: String
  public let target: ChatDispatchTarget
  public let matches: @Sendable (PreparedChatRequest) -> Bool

  @preconcurrency
  public init(
    name: String,
    target: ChatDispatchTarget,
    matches: @escaping @Sendable (PreparedChatRequest) -> Bool
  ) {
    self.name = name
    self.target = target
    self.matches = matches
  }
}

public enum ChatRoutingDecision: Sendable {
  case swiftLMProxy
  case videoBackend(VideoChatRouteRequest)
  case failure(ChatDispatchFailure)
}

public let defaultChatDispatchRules: [ChatDispatchRule] = [
  ChatDispatchRule(name: "embeddingModelsRejectChat", target: .failure(.embeddingModel)) {
    request in
    request.model.kind == .embedding
  },
  ChatDispatchRule(
    name: "videoRequiresChatCompletions", target: .failure(.unsupportedVideoEndpoint)
  ) { request in
    request.mediaInspection.containsVideo && request.endpoint != .chatCompletions
  },
  ChatDispatchRule(name: "videoRequiresCapability", target: .failure(.unsupportedVideoInput)) {
    request in
    request.mediaInspection.containsVideo && !request.model.capabilities.video
  },
  ChatDispatchRule(name: "videoAudio", target: .failure(.unsupportedVideoAudio)) { request in
    request.mediaInspection.containsVideo && request.mediaInspection.containsAudio
      && !request.model.capabilities.audio
  },
  ChatDispatchRule(name: "mlxVideo", target: .mlxVideo) { request in
    request.endpoint == .chatCompletions
      && request.mediaInspection.containsVideo
      && request.model.kind == .chat
      && request.model.capabilities.video
  },
  ChatDispatchRule(name: "swiftLMProxy", target: .swiftLMProxy) { request in
    !request.mediaInspection.containsVideo && request.model.kind == .chat
  },
]

public enum BackendChatResult: Sendable {
  case buffered(statusCode: Int, contentType: String, body: Data)
  case streaming(
    statusCode: Int,
    contentType: String,
    events: AsyncThrowingStream<BackendStreamEvent, Error>,
    appendDoneFrame: Bool,
    lifetimeToken: BackendLifetimeToken?
  )
}

public enum BackendStreamEvent: Sendable, Equatable {
  case rawBytes(Data)
  case role(id: String, created: Int, model: String, role: String)
  case content(id: String, created: Int, model: String, content: String)
  case finish(id: String, created: Int, model: String, finishReason: String, usage: BackendUsage?)
}

public struct BackendUsage: Codable, Equatable, Sendable {
  public let promptTokens: Int
  public let completionTokens: Int
  public let totalTokens: Int

  public init(promptTokens: Int, completionTokens: Int, totalTokens: Int) {
    self.promptTokens = promptTokens
    self.completionTokens = completionTokens
    self.totalTokens = totalTokens
  }

  enum CodingKeys: String, CodingKey {
    case promptTokens = "prompt_tokens"
    case completionTokens = "completion_tokens"
    case totalTokens = "total_tokens"
  }
}

public final class BackendLifetimeToken: @unchecked Sendable {
  private let lock = NSLock()
  private var didFinish = false
  private let onFinish: @Sendable () async -> Void

  @preconcurrency
  public init(onFinish: @escaping @Sendable () async -> Void) {
    self.onFinish = onFinish
  }

  deinit {
    if markFinished() {
      let onFinish = self.onFinish
      Task {
        await onFinish()
      }
    }
  }

  public func finish() async {
    guard markFinished() else {
      return
    }
    await onFinish()
  }

  private func markFinished() -> Bool {
    lock.lock()
    defer {
      lock.unlock()
    }
    if didFinish {
      return false
    }
    didFinish = true
    return true
  }
}

public struct BackendStreamingBodySequence: AsyncSequence, Sendable {
  public typealias Element = ByteBuffer

  private let events: AsyncThrowingStream<BackendStreamEvent, Error>
  private let appendDoneFrame: Bool
  private let lifetimeToken: BackendLifetimeToken?

  public init(
    events: AsyncThrowingStream<BackendStreamEvent, Error>,
    appendDoneFrame: Bool,
    lifetimeToken: BackendLifetimeToken?
  ) {
    self.events = events
    self.appendDoneFrame = appendDoneFrame
    self.lifetimeToken = lifetimeToken
  }

  public func makeAsyncIterator() -> Iterator {
    Iterator(
      upstream: events.makeAsyncIterator(),
      appendDoneFrame: appendDoneFrame,
      lifetimeToken: lifetimeToken
    )
  }

  public struct Iterator: AsyncIteratorProtocol {
    private var upstream: AsyncThrowingStream<BackendStreamEvent, Error>.Iterator
    private let appendDoneFrame: Bool
    private let lifetimeToken: BackendLifetimeToken?
    private var sentDoneFrame = false
    private var didFinish = false

    fileprivate init(
      upstream: AsyncThrowingStream<BackendStreamEvent, Error>.Iterator,
      appendDoneFrame: Bool,
      lifetimeToken: BackendLifetimeToken?
    ) {
      self.upstream = upstream
      self.appendDoneFrame = appendDoneFrame
      self.lifetimeToken = lifetimeToken
    }

    public mutating func next() async throws -> ByteBuffer? {
      if didFinish {
        return nil
      }
      do {
        guard let event = try await upstream.next() else {
          if appendDoneFrame, !sentDoneFrame {
            sentDoneFrame = true
            return ByteBuffer(data: backendDoneFrame())
          }
          didFinish = true
          await lifetimeToken?.finish()
          return nil
        }
        return ByteBuffer(data: try encodeBackendStreamEvent(event))
      } catch {
        didFinish = true
        await lifetimeToken?.finish()
        throw error
      }
    }
  }
}

public func parseChatIngress(
  endpoint: OpenAIChatEndpoint,
  bodyData: Data
) throws -> ParsedChatIngress {
  guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] else {
    throw ChatIngressError.invalidJSON
  }
  guard let modelID = json["model"] as? String else {
    throw ChatIngressError.missingModel
  }
  let mediaInspection: ChatMediaInspection
  do {
    mediaInspection = try inspectOpenAIVideoInputs(in: json)
  } catch let error as OpenAIVideoParseError {
    throw ChatIngressError.invalidVideo(error)
  }
  return ParsedChatIngress(
    endpoint: endpoint,
    bodyData: bodyData,
    json: json,
    modelID: modelID,
    wantsStream: endpoint.generatesText && (json["stream"] as? Bool) == true,
    mediaInspection: mediaInspection
  )
}

public func prepareChatRequest(
  ingress: ParsedChatIngress,
  bodyData: Data,
  json: [String: Any],
  model: ModelDescriptor
) -> PreparedChatRequest {
  PreparedChatRequest(
    endpoint: ingress.endpoint,
    bodyData: bodyData,
    json: json,
    model: model,
    wantsStream: ingress.wantsStream,
    mediaInspection: ingress.mediaInspection
  )
}

public func dispatchChatRequest(
  _ request: PreparedChatRequest,
  rules: [ChatDispatchRule] = defaultChatDispatchRules
) -> ChatRoutingDecision {
  for rule in rules where rule.matches(request) {
    switch rule.target {
    case .mlxVideo:
      return .videoBackend(
        VideoChatRouteRequest(
          model: request.model,
          endpoint: request.endpoint,
          bodyData: request.bodyData,
          wantsStream: request.wantsStream,
          videos: request.mediaInspection.videos
        ))
    case .swiftLMProxy:
      return .swiftLMProxy
    case .failure(let failure):
      return .failure(failure)
    }
  }
  return .failure(.unsupportedVideoInput)
}

public func chatRoutingDecision(
  path: String,
  bodyData: Data,
  model: ModelDescriptor,
  wantsStream: Bool,
  videoInspection: ChatMediaInspection
) -> ChatRoutingDecision {
  let endpoint = OpenAIChatEndpoint(rawValue: path) ?? .chatCompletions
  let prepared = PreparedChatRequest(
    endpoint: endpoint,
    bodyData: bodyData,
    json: [:],
    model: model,
    wantsStream: wantsStream,
    mediaInspection: videoInspection
  )
  return dispatchChatRequest(prepared)
}

public func backendErrorResult(
  statusCode: Int,
  message: String,
  type: String,
  code: String? = nil
) -> BackendChatResult {
  let envelope = ChatErrorEnvelope(
    error: ChatErrorEnvelope.Body(message: message, type: type, code: code)
  )
  let body = (try? JSONEncoder().encode(envelope)) ?? Data()
  return .buffered(statusCode: statusCode, contentType: "application/json", body: body)
}

/// Rewrites a backend chat result so its `model` field echoes the
/// client-requested model identifier (OpenAI canonical behavior) and so
/// streaming deltas only carry `role` on the first chunk that announces it.
///
/// The SwiftLM proxy passes upstream bytes through verbatim, so the upstream
/// echoes whatever id it has (typically the on-disk snapshot path) and may
/// repeat `role: "assistant"` on every chunk. This wrapper normalizes both at
/// the broker boundary without re-implementing the backend's SSE producer.
public func canonicalizeBackendChatResult(
  _ result: BackendChatResult,
  requestedModelID: String
) -> BackendChatResult {
  switch result {
  case .buffered(let statusCode, let contentType, let body):
    return .buffered(
      statusCode: statusCode,
      contentType: contentType,
      body: rewriteBufferedChatBody(body, requestedModelID: requestedModelID)
    )
  case .streaming(
    let statusCode, let contentType, let events, let appendDoneFrame, let lifetimeToken):
    return .streaming(
      statusCode: statusCode,
      contentType: contentType,
      events: canonicalizeChatSSEStream(events: events, requestedModelID: requestedModelID),
      appendDoneFrame: appendDoneFrame,
      lifetimeToken: lifetimeToken
    )
  }
}

func rewriteBufferedChatBody(_ body: Data, requestedModelID: String) -> Data {
  do {
    var fields = try JSONDecoder().decode([String: JSONValue].self, from: body)
    switch fields["model"] {
    case .object(var reference):
      reference["id"] = .string(requestedModelID)
      fields["model"] = .object(reference)
    case .string:
      fields["model"] = .string(requestedModelID)
    default:
      return body
    }
    return try JSONEncoder().encode(fields)
  } catch {
    log.debug("chat.preserved_raw_response")
    return body
  }
}

func canonicalizeChatSSEStream(
  events: AsyncThrowingStream<BackendStreamEvent, Error>,
  requestedModelID: String
) -> AsyncThrowingStream<BackendStreamEvent, Error> {
  AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
    let task = Task {
      var pending = Data()
      var sentFirstRole = false
      do {
        for try await event in events {
          try Task.checkCancellation()
          guard case .rawBytes(let bytes) = event else {
            if !pending.isEmpty {
              continuation.yield(.rawBytes(pending))
              pending.removeAll(keepingCapacity: true)
            }
            continuation.yield(event)
            continue
          }
          // The host can split an extended UTF-8 character across transport chunks.
          pending.append(bytes)
          while let separator = nextSSESeparator(in: pending) {
            let raw = pending[..<separator.lowerBound]
            let terminator = pending[separator]
            pending.removeSubrange(..<separator.upperBound)
            guard let frame = String(data: raw, encoding: .utf8) else {
              continuation.yield(.rawBytes(raw + terminator))
              continue
            }
            let rewritten = rewriteSSEFrame(
              frame,
              requestedModelID: requestedModelID,
              sentFirstRole: &sentFirstRole
            )
            continuation.yield(.rawBytes(Data(rewritten.utf8) + terminator))
          }
        }
        if !pending.isEmpty {
          continuation.yield(.rawBytes(pending))
        }
        continuation.finish()
      } catch {
        continuation.finish(throwing: error)
      }
    }
    continuation.onTermination = { @Sendable _ in
      task.cancel()
    }
  }
}

private func nextSSESeparator(in bytes: Data) -> Range<Data.Index>? {
  let crlf = bytes.range(of: Data("\r\n\r\n".utf8))
  let lf = bytes.range(of: Data("\n\n".utf8))
  return [crlf, lf].compactMap(\.self).min { $0.lowerBound < $1.lowerBound }
}

func rewriteSSEFrame(
  _ frame: String,
  requestedModelID: String,
  sentFirstRole: inout Bool
) -> String {
  let trimmed = frame.hasSuffix("\r") ? String(frame.dropLast()) : frame
  let lines = trimmed.components(separatedBy: .newlines)
  var rewritten: [String] = []
  rewritten.reserveCapacity(lines.count)
  for line in lines {
    guard line.hasPrefix("data: ") else {
      rewritten.append(line)
      continue
    }
    let payload = String(line.dropFirst("data: ".count))
    if payload == "[DONE]" {
      rewritten.append(line)
      continue
    }
    guard let payloadData = payload.data(using: .utf8),
      var obj = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any]
    else {
      rewritten.append(line)
      continue
    }
    if obj["model"] != nil {
      obj["model"] = requestedModelID
    }
    if var choices = obj["choices"] as? [[String: Any]] {
      var changed = false
      for i in choices.indices {
        guard var delta = choices[i]["delta"] as? [String: Any], delta["role"] != nil else {
          continue
        }
        if sentFirstRole {
          delta.removeValue(forKey: "role")
          choices[i]["delta"] = delta
          changed = true
        } else {
          sentFirstRole = true
        }
      }
      if changed {
        obj["choices"] = choices
      }
    }
    guard let reEncoded = try? JSONSerialization.data(withJSONObject: obj, options: []),
      let reText = String(data: reEncoded, encoding: .utf8)
    else {
      rewritten.append(line)
      continue
    }
    rewritten.append("data: \(reText)")
  }
  return rewritten.joined(separator: "\n")
}

public func renderBackendChatResult(_ result: BackendChatResult) -> Response {
  switch result {
  case .buffered(let statusCode, let contentType, let body):
    return Response(
      status: HTTPResponse.Status(code: numericCast(statusCode)),
      headers: [.contentType: contentType],
      body: .init(byteBuffer: ByteBuffer(data: body))
    )
  case .streaming(
    let statusCode, let contentType, let events, let appendDoneFrame, let lifetimeToken):
    let body = ResponseBody(
      asyncSequence: BackendStreamingBodySequence(
        events: events,
        appendDoneFrame: appendDoneFrame,
        lifetimeToken: lifetimeToken
      ))
    return Response(
      status: HTTPResponse.Status(code: numericCast(statusCode)),
      headers: [
        .contentType: contentType,
        .cacheControl: "no-cache",
      ],
      body: body
    )
  }
}

public func encodeBackendStreamEvent(_ event: BackendStreamEvent) throws -> Data {
  switch event {
  case .rawBytes(let data):
    return data
  case .role(let id, let created, let model, let role):
    let chunk = ChatCompletionChunk(
      id: id,
      created: created,
      model: model,
      choices: [
        ChatCompletionChunk.Choice(
          index: 0,
          delta: ChatCompletionChunk.Delta(role: role, content: nil),
          finishReason: nil
        )
      ],
      usage: nil
    )
    return try encodeSSEData(chunk)
  case .content(let id, let created, let model, let content):
    let chunk = ChatCompletionChunk(
      id: id,
      created: created,
      model: model,
      choices: [
        ChatCompletionChunk.Choice(
          index: 0,
          delta: ChatCompletionChunk.Delta(role: nil, content: content),
          finishReason: nil
        )
      ],
      usage: nil
    )
    return try encodeSSEData(chunk)
  case .finish(let id, let created, let model, let finishReason, let usage):
    let chunk = ChatCompletionChunk(
      id: id,
      created: created,
      model: model,
      choices: [
        ChatCompletionChunk.Choice(
          index: 0,
          delta: ChatCompletionChunk.Delta(role: nil, content: nil),
          finishReason: finishReason
        )
      ],
      usage: usage
    )
    return try encodeSSEData(chunk)
  }
}

public func backendDoneFrame() -> Data {
  Data("data: [DONE]\n\n".utf8)
}

private struct ChatErrorEnvelope: Codable {
  let error: Body

  struct Body: Codable {
    let message: String
    let type: String
    let code: String?
  }
}

private struct ChatCompletionChunk: Encodable {
  let id: String
  let object = "chat.completion.chunk"
  let created: Int
  let model: String
  let choices: [Choice]
  let usage: BackendUsage?

  struct Choice: Encodable {
    let index: Int
    let delta: Delta
    let finishReason: String?

    enum CodingKeys: String, CodingKey {
      case index
      case delta
      case finishReason = "finish_reason"
    }
  }

  struct Delta: Encodable {
    let role: String?
    let content: String?
  }
}

func encodeSSEData<T: Encodable>(_ value: T) throws -> Data {
  let payload = try JSONEncoder().encode(value)
  var data = Data("data: ".utf8)
  data.append(payload)
  data.append(Data("\n\n".utf8))
  return data
}
