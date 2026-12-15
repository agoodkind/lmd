//
//  ChatHost.swift
//  lmd-model-host
//
//  Serves chat requests by supervising the prebuilt SwiftLM binary inside the
//  helper process and proxying OpenAI HTTP response bytes back to the broker as
//  XPC frames. The helper owns the SwiftLM child and stops it on shutdown.
//

import AppLogger
import Darwin
import Dispatch
import Foundation
import SwiftLMBackend
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMTrace

private let log = AppLogger.logger(category: "ChatHost")

enum ChatHostError: Error, CustomStringConvertible {
  case missingSwiftLMBinaryPath
  case noEphemeralPort
  case swiftLMReadyTimeout(model: String, seconds: TimeInterval)
  case unsupportedEndpoint(String?)
  case serverNotLoaded

  var description: String {
    switch self {
    case .missingSwiftLMBinaryPath:
      return "missing --swiftlm-binary for chat host"
    case .noEphemeralPort:
      return "no ephemeral localhost port available for SwiftLM child"
    case .swiftLMReadyTimeout(let model, let seconds):
      return "SwiftLM child for \(model) did not become ready within \(seconds)s"
    case .unsupportedEndpoint(let endpoint):
      return "unsupported chat endpoint \(endpoint ?? "<missing>")"
    case .serverNotLoaded:
      return "chat server not loaded"
    }
  }
}

actor ChatHost {
  private let modelPath: String
  private let binaryPath: String
  private let logPath: String?
  private let contextLength: Int?
  private let promptLimit: Int?
  private let chatOptions: ChatLoadOptions?
  private let session: URLSession
  private var server: SwiftLMServer?
  private var port: Int?
  /// Published whenever the SwiftLM child PID changes (nonzero on spawn, 0 on
  /// stop), so the host process can reap the child from a signal handler.
  private let onChildPIDChange: @Sendable (pid_t) -> Void

  init(
    modelPath: String,
    binaryPath: String?,
    logPath: String?,
    contextLength: Int?,
    chatOptions: ChatLoadOptions?,
    promptLimit: Int? = nil,
    upstream: (port: Int, session: URLSession)? = nil,
    onChildPIDChange: @escaping @Sendable (pid_t) -> Void = { _ in }
  ) throws {
    guard let binaryPath, !binaryPath.isEmpty else {
      throw ChatHostError.missingSwiftLMBinaryPath
    }
    self.modelPath = modelPath
    self.binaryPath = binaryPath
    self.logPath = logPath
    self.contextLength = contextLength
    self.promptLimit = promptLimit
    self.chatOptions = chatOptions
    if let upstream {
      self.session = upstream.session
    } else {
      let configuration = URLSessionConfiguration.ephemeral
      // Keep model traffic independent of readiness and memory probes.
      if let connections = chatOptions?.connectionLimit,
        connections > configuration.httpMaximumConnectionsPerHost
      {
        configuration.httpMaximumConnectionsPerHost = connections
      }
      self.session = URLSession(configuration: configuration)
    }
    self.port = upstream?.port
    self.onChildPIDChange = onChildPIDChange
  }

  func load() throws {
    let childPort = try reserveEphemeralLocalhostPort()
    let config = SwiftLMServerConfig(
      binaryPath: binaryPath,
      port: childPort,
      logFilePath: logPath,
      promptLimit: promptLimit
    )
    let childServer = SwiftLMServer(
      model: modelPath,
      contextSize: contextLength,
      config: config,
      chatOptions: chatOptions
    ) { message in
      log.notice("chat.child \(message, privacy: .public)")
    }
    try childServer.start()
    // Publish the PID as soon as the child exists so a signal arriving mid-load
    // still reaps it.
    onChildPIDChange(childServer.process?.processIdentifier ?? 0)
    guard childServer.waitReady() else {
      childServer.terminateNow()
      onChildPIDChange(0)
      throw ChatHostError.swiftLMReadyTimeout(
        model: modelPath,
        seconds: config.readyTimeout
      )
    }
    server = childServer
    port = childPort
    log.notice(
      "chat.loaded model=\(self.modelPath, privacy: .public) child_port=\(childPort, privacy: .public)"
    )
  }

  func shutdown() {
    server?.terminateNow()
    server = nil
    port = nil
    onChildPIDChange(0)
  }

  func stats() async -> BackendStats? {
    guard let port, let process = server?.process, process.isRunning else { return nil }
    do {
      let stats = try await ChatMemory.sample(port: port, processID: process.processIdentifier)
      guard process === server?.process, process.isRunning else { return nil }
      return stats
    } catch {
      log.error("chat.memory_unavailable error=\(error.localizedDescription, privacy: .public)")
      return nil
    }
  }

  func serve(
    _ request: BackendRequest,
    send: @escaping @Sendable (BackendFrame) -> Void
  ) async {
    guard request.clusterPrompts == nil else {
      send(
        .failed(requestID: request.requestID, message: "Load a cluster to submit token batches."))
      return
    }
    await SwiftLMMetrics.withRequestSpan(
      "chat.request",
      modelID: modelPath,
      modelKind: "chat",
      requestID: request.requestID
    ) {
      do {
        try Task.checkCancellation()
        try await proxy(request, send: send)
      } catch {
        let message = Task.isCancelled ? "Chat request canceled." : "\(error)"
        log.debug(
          "chat.request_ended request=\(request.requestID, privacy: .public) canceled=\(Task.isCancelled, privacy: .public)"
        )
        send(.failed(requestID: request.requestID, message: message))
      }
    }
  }

  private func proxy(
    _ request: BackendRequest,
    send: @escaping @Sendable (BackendFrame) -> Void
  ) async throws {
    let timing = ChatRequestTiming(
      modelPath: modelPath,
      requestID: request.requestID,
      stream: request.stream,
      endpointPath: request.endpointPath
    )
    do {
      try await proxyMeasured(request, send: send, timing: timing)
      timing.finish(outcome: "completed")
      if let memory = await stats() { send(memory.frame) }
    } catch {
      timing.finish(outcome: "failed", error: error)
      throw error
    }
  }

  private func proxyMeasured(
    _ request: BackendRequest,
    send: @escaping @Sendable (BackendFrame) -> Void,
    timing: ChatRequestTiming
  ) async throws {
    guard let port else {
      throw ChatHostError.serverNotLoaded
    }
    let endpointPath: String
    if request.cacheAction != nil {
      endpointPath = "/swiftlmd/prompt-cache"
    } else {
      endpointPath = try validatedEndpointPath(request.endpointPath)
    }
    guard let url = URL(string: "http://localhost:\(port)\(endpointPath)") else {
      throw ChatHostError.unsupportedEndpoint(request.endpointPath)
    }
    var upstreamRequest = URLRequest(url: url, timeoutInterval: 600)
    upstreamRequest.httpMethod = request.cacheAction?.rawValue ?? "POST"
    if request.cacheAction == nil {
      upstreamRequest.httpBody = request.openAIBody
      upstreamRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
    }
    for (field, value) in request.headers {
      upstreamRequest.setValue(value, forHTTPHeaderField: field)
    }
    if request.stream {
      upstreamRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
      try await proxyStreaming(
        request,
        upstreamRequest: upstreamRequest,
        send: send,
        timing: timing
      )
      return
    }
    try await proxyBuffered(
      request,
      upstreamRequest: upstreamRequest,
      send: send,
      timing: timing
    )
  }

  private func proxyStreaming(
    _ request: BackendRequest,
    upstreamRequest: URLRequest,
    send: @Sendable (BackendFrame) -> Void,
    timing: ChatRequestTiming
  ) async throws {
    let (bytes, response) = try await session.bytes(for: upstreamRequest)
    let transfer = bytes.task
    try await withTaskCancellationHandler {
      try Task.checkCancellation()
      try await forward(
        bytes, response: response, id: request.requestID, send: send, timing: timing)
    } onCancel: {
      transfer.cancel()
    }
  }

  private func forward(
    _ bytes: URLSession.AsyncBytes,
    response: URLResponse,
    id: UUID,
    send: @Sendable (BackendFrame) -> Void,
    timing: ChatRequestTiming
  ) async throws {
    let httpResponse = response as? HTTPURLResponse
    let statusCode = httpResponse?.statusCode ?? 502
    let contentType =
      httpResponse?.value(forHTTPHeaderField: "Content-Type") ?? "text/event-stream"
    timing.markResponseStarted(statusCode: statusCode, contentType: contentType)
    send(
      .responseStarted(
        requestID: id,
        statusCode: statusCode,
        contentType: contentType
      ))

    var iterator = bytes.makeAsyncIterator()
    let chunkSize = 4_096
    var boundary = ChatStreamBoundary()
    while true {
      try Task.checkCancellation()
      var rawBytes: [UInt8] = []
      rawBytes.reserveCapacity(chunkSize)
      while rawBytes.count < chunkSize {
        try Task.checkCancellation()
        guard let byte = try await iterator.next() else {
          break
        }
        rawBytes.append(byte)
        if boundary.consumed(byte) {
          break
        }
      }
      try Task.checkCancellation()
      if rawBytes.isEmpty {
        send(.done(requestID: id))
        return
      }
      let chunk = Data(rawBytes)
      timing.observeStreamingChunk(chunk)
      send(.chunk(requestID: id, data: chunk))
    }
  }

  private func proxyBuffered(
    _ request: BackendRequest,
    upstreamRequest: URLRequest,
    send: @Sendable (BackendFrame) -> Void,
    timing: ChatRequestTiming
  ) async throws {
    let (data, response) = try await session.data(for: upstreamRequest)
    try Task.checkCancellation()
    let httpResponse = response as? HTTPURLResponse
    let statusCode = httpResponse?.statusCode ?? 502
    let contentType = httpResponse?.value(forHTTPHeaderField: "Content-Type") ?? "application/json"
    timing.markResponseStarted(statusCode: statusCode, contentType: contentType)
    timing.observeBufferedBody(data)
    send(
      .responseStarted(
        requestID: request.requestID,
        statusCode: statusCode,
        contentType: contentType
      ))
    send(.chunk(requestID: request.requestID, data: data))
    send(.done(requestID: request.requestID))
  }

  private func validatedEndpointPath(_ endpointPath: String?) throws -> String {
    switch endpointPath {
    case "/v1/chat/completions", "/v1/completions", "/v1/chat/completions/count_tokens",
      "/tokenize", "/detokenize", "/apply-template", "/v1/rerank", "/v1/judgments",
      "/v1/systemone":
      return endpointPath ?? ""
    default:
      throw ChatHostError.unsupportedEndpoint(endpointPath)
    }
  }
}

// MARK: - ChatStreamBoundary

/// Flush each server-sent event as soon as its blank line arrives.
struct ChatStreamBoundary {
  private var lastWasNewline = false

  mutating func consumed(_ byte: UInt8) -> Bool {
    if byte == UInt8(ascii: "\r") { return false }
    let newline = byte == UInt8(ascii: "\n")
    let complete = lastWasNewline && newline
    lastWasNewline = newline
    return complete
  }
}

private final class ChatRequestTiming {
  private let modelPath: String
  private let requestID: UUID
  private let stream: Bool
  private let tracker: PhaseTracker
  private let startedNanoseconds: UInt64
  private var observer = ChatSSETokenObserver()
  private var firstTokenNanoseconds: UInt64?
  private var previousTokenNanoseconds: UInt64?
  private var tokenEventCount = 0
  private var responseBytes = 0
  private var statusCode: Int?
  private var contentType: String?

  init(
    modelPath: String,
    requestID: UUID,
    stream: Bool,
    endpointPath: String?
  ) {
    self.modelPath = modelPath
    self.requestID = requestID
    self.stream = stream
    self.tracker = PhaseTracker(
      modelID: modelPath,
      modelKind: "chat",
      requestID: requestID,
      spanName: "chat.request"
    )
    self.startedNanoseconds = DispatchTime.now().uptimeNanoseconds
    tracker.mark(
      TracePhase.Chat.requestPrePrompt.rawValue,
      attributes: [
        "endpoint": endpointPath ?? "unknown",
        "stream": "\(stream)",
      ]
    )
  }

  func markResponseStarted(statusCode: Int, contentType: String) {
    self.statusCode = statusCode
    self.contentType = contentType
    tracker.mark(
      TracePhase.Chat.requestPostPrompt.rawValue,
      attributes: [
        "content_type": contentType,
        "status_code": "\(statusCode)",
      ]
    )
    tracker.mark(
      TracePhase.Chat.requestPreGenerate.rawValue,
      attributes: ["stream": "\(stream)"]
    )
  }

  func observeStreamingChunk(_ data: Data) {
    responseBytes += data.count
    let tokenEvents = observer.tokenEventCount(in: data)
    guard tokenEvents > 0 else {
      return
    }
    for _ in 0..<tokenEvents {
      observeTokenEvent()
    }
  }

  func observeBufferedBody(_ data: Data) {
    responseBytes += data.count
  }

  func finish(outcome: String, error: Error? = nil) {
    var attributes = [
      "outcome": outcome,
      "response_bytes": "\(responseBytes)",
      "stream": "\(stream)",
      "token_events": "\(tokenEventCount)",
    ]
    if let statusCode {
      attributes["status_code"] = "\(statusCode)"
    }
    if let contentType {
      attributes["content_type"] = contentType
    }
    if let error {
      attributes["error"] = "\(error)"
    }
    tracker.mark(TracePhase.Chat.requestPostGenerate.rawValue, attributes: attributes)
    tracker.mark(TracePhase.Chat.requestPreReturn.rawValue, attributes: attributes)
    tracker.finish(attributes: attributes)
    // Completion tokens streamed for this request. The proxy sees the child's
    // SSE deltas, not a structured usage object, so the observed token-event
    // count is the available token signal for the chat path.
    SwiftLMMetrics.addCounter(
      "lmd_tokens_total",
      tokenEventCount,
      labels: [
        ("model_id", modelPath),
        ("model_kind", "chat"),
      ]
    )
  }

  private func observeTokenEvent() {
    let now = DispatchTime.now().uptimeNanoseconds
    tokenEventCount += 1
    if let previousTokenNanoseconds {
      SwiftLMMetrics.observeSeconds(
        "lmd_chat_inter_token_seconds",
        Double(now - previousTokenNanoseconds) / 1_000_000_000,
        labels: [
          ("model_id", modelPath),
          ("model_kind", "chat"),
        ]
      )
    } else {
      firstTokenNanoseconds = now
      SwiftLMMetrics.observeSeconds(
        "lmd_chat_time_to_first_token_seconds",
        Double(now - startedNanoseconds) / 1_000_000_000,
        labels: [
          ("model_id", modelPath),
          ("model_kind", "chat"),
        ]
      )
      tracker.mark(
        TracePhase.Chat.requestPostFirstToken.rawValue,
        attributes: ["token_events": "\(tokenEventCount)"]
      )
    }
    self.previousTokenNanoseconds = now
  }
}

private struct ChatSSETokenObserver {
  private var carry = ""

  mutating func tokenEventCount(in data: Data) -> Int {
    guard let text = String(data: data, encoding: .utf8) else {
      return 0
    }
    carry += text
    var count = 0
    while let separator = nextSeparator(in: carry) {
      let frame = String(carry[..<separator.range.lowerBound])
      carry = String(carry[separator.range.upperBound...])
      if frameContainsTokenEvent(frame) {
        count += 1
      }
    }
    return count
  }

  private func nextSeparator(in text: String) -> ChatSSESeparator? {
    let crlf = text.range(of: "\r\n\r\n")
    let lf = text.range(of: "\n\n")
    switch (crlf, lf) {
    case (let crlf?, let lf?):
      return crlf.lowerBound <= lf.lowerBound
        ? ChatSSESeparator(range: crlf) : ChatSSESeparator(range: lf)
    case (let crlf?, nil):
      return ChatSSESeparator(range: crlf)
    case (nil, let lf?):
      return ChatSSESeparator(range: lf)
    case (nil, nil):
      return nil
    }
  }

  private func frameContainsTokenEvent(_ frame: String) -> Bool {
    let lines = frame.components(separatedBy: .newlines)
    for line in lines where line.hasPrefix("data: ") {
      let payload = String(line.dropFirst("data: ".count))
      if payload == "[DONE]" {
        continue
      }
      guard let data = payload.data(using: .utf8),
        let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
        let choices = object["choices"] as? [[String: Any]]
      else {
        continue
      }
      for choice in choices {
        if let text = choice["text"] as? String, !text.isEmpty {
          return true
        }
        guard let delta = choice["delta"] as? [String: Any],
          let content = delta["content"] as? String,
          !content.isEmpty
        else {
          continue
        }
        return true
      }
    }
    return false
  }
}

private struct ChatSSESeparator {
  let range: Range<String.Index>
}

private func reserveEphemeralLocalhostPort() throws -> Int {
  let descriptor = socket(AF_INET, SOCK_STREAM, 0)
  guard descriptor >= 0 else {
    throw ChatHostError.noEphemeralPort
  }
  defer {
    close(descriptor)
  }

  var reuse: Int32 = 1
  setsockopt(
    descriptor,
    SOL_SOCKET,
    SO_REUSEADDR,
    &reuse,
    socklen_t(MemoryLayout<Int32>.size)
  )

  var address = sockaddr_in()
  address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
  address.sin_family = sa_family_t(AF_INET)
  address.sin_port = in_port_t(0).bigEndian
  address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

  let bindResult = withUnsafePointer(to: &address) { pointer in
    pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { rebound in
      bind(descriptor, rebound, socklen_t(MemoryLayout<sockaddr_in>.size))
    }
  }
  guard bindResult == 0 else {
    throw ChatHostError.noEphemeralPort
  }

  var boundAddress = sockaddr_in()
  var boundLength = socklen_t(MemoryLayout<sockaddr_in>.size)
  let nameResult = withUnsafeMutablePointer(to: &boundAddress) { pointer in
    pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { rebound in
      getsockname(descriptor, rebound, &boundLength)
    }
  }
  guard nameResult == 0 else {
    throw ChatHostError.noEphemeralPort
  }
  return Int(UInt16(bigEndian: boundAddress.sin_port))
}
