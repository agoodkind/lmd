//
//  BrokerBenchBackend.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "BrokerBenchBackend")
private let signposter = AppLogger.signposter()
private let successCodes = 200..<300
private let preloadTimeout: TimeInterval = 600
private let unloadTimeout: TimeInterval = 30
private let timeoutGrace: TimeInterval = 5

// MARK: - BrokerBenchBackend

public final class BrokerBenchBackend: MeasuredBenchBackend, @unchecked Sendable {
  public enum ReferenceEngine: String, Codable, Sendable {
    case omlx
    case splash

    public func configuration(for config: BenchConfig) -> BenchConfig {
      BenchConfig(
        promptsDir: config.promptsDir,
        resultsDir: "\(config.resultsDir)/\(rawValue)",
        repoPath: config.repoPath,
        models: config.models,
        variants: config.variants,
        skipExisting: config.skipExisting,
        testTimeoutSeconds: config.testTimeoutSeconds,
        parallelismPerModel: config.parallelismPerModel,
        runLabel: config.runLabel)
    }
  }

  private struct Catalog: Decodable {
    struct Model: Decodable {
      let id: String
    }

    let data: [Model]
  }

  private let reference: ReferenceEngine?
  private let available: Set<String>
  public let brokerBase: String
  public let session: URLSession

  private let lock = NSLock()
  private var loadedModels: Set<String> = []

  public init(
    brokerHost: String = "localhost",
    brokerPort: Int = 5_400,
    session: URLSession = .shared
  ) {
    self.reference = nil
    self.available = []
    self.brokerBase = "http://\(brokerHost):\(brokerPort)"
    self.session = session
  }

  public init(reference: ReferenceEngine, port: UInt16, session: URLSession = .shared) async throws
  {
    let base = "http://127.0.0.1:\(port)"
    guard port > 0, let url = URL(string: "\(base)/v1/models") else { throw BrokerError.badURL }
    let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
    let interval = signposter.beginInterval("bench.models", id: signposter.makeSignpostID())
    defer { signposter.endInterval("bench.models", interval) }
    let (data, response) = try await session.data(for: request, delegate: RejectRedirects())
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard successCodes.contains(status) else {
      throw BrokerError.catalogFailed(status)
    }
    self.available = Set(try JSONDecoder().decode(Catalog.self, from: data).data.map(\.id))
    self.reference = reference
    self.brokerBase = base
    self.session = session
  }

  // MARK: - BenchBackend

  public func loadIfNeeded(_ model: BenchModelSpec) throws {
    if reference != nil {
      guard available.contains(model.id) else { throw BrokerError.unavailable(model.id) }
      return
    }
    lock.lock()
    if loadedModels.contains(model.id) {
      lock.unlock()
      return
    }
    lock.unlock()

    let body = try JSONSerialization.data(withJSONObject: ["model": model.id])
    let (status, data) = postSync(path: "/swiftlmd/preload", body: body, timeout: preloadTimeout)
    if !successCodes.contains(status) {
      let text = String(data: data, encoding: .utf8) ?? "status \(status)"
      throw BrokerError.preloadFailed(model: model.id, message: text)
    }
    lock.lock()
    loadedModels.insert(model.id)
    lock.unlock()
  }

  public func runChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) async throws -> Data {
    let result = try await runMeasuredChat(
      model: model,
      variant: variant,
      systemPrompt: systemPrompt,
      userContent: userContent,
      timeout: timeout)
    return result.response
  }

  public func runMeasuredChat(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) async throws -> BenchChatResult {
    let request = try chatRequest(
      model: model,
      variant: variant,
      systemPrompt: systemPrompt,
      userContent: userContent,
      timeout: timeout)
    return try await streamChat(request, model: model.id, endToken: variant.endToken)
  }

  func chatRequest(
    model: BenchModelSpec,
    variant: BenchVariant,
    systemPrompt: String,
    userContent: String,
    timeout: TimeInterval
  ) throws -> URLRequest {
    let messages: [JSONValue] = [
      .object(["role": .string("system"), "content": .string(systemPrompt)]),
      .object(["role": .string("user"), "content": .string(userContent)]),
    ]
    let maxTokens = model.maxTokensOverride ?? variant.maxTokens
    var body: [String: JSONValue] = [
      "model": .string(model.id),
      "messages": .array(messages),
      "max_tokens": .int(maxTokens),
      "stream": .bool(true),
      "stream_options": .object(["include_usage": .bool(true)]),
    ]
    if variant.thinking {
      body["enable_thinking"] = .bool(true)
    }
    if let endToken = variant.endToken {
      body["ignore_eos"] = .bool(endToken == .ignore)
    }
    guard let url = URL(string: "\(brokerBase)/v1/chat/completions") else {
      throw BrokerError.badURL
    }
    var request = URLRequest(url: url, timeoutInterval: timeout)
    request.httpMethod = "POST"
    request.httpBody = try JSONEncoder().encode(body)
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
    return request
  }

  private func streamChat(
    _ request: URLRequest, model: String, endToken: BenchVariant.EndToken?
  ) async throws -> BenchChatResult {
    let interval = signposter.beginInterval("bench.chat", id: signposter.makeSignpostID())
    defer { signposter.endInterval("bench.chat", interval) }
    let start = ContinuousClock.now
    let delegate = reference.map { _ in RejectRedirects() }
    let (bytes, response) = try await session.bytes(for: request, delegate: delegate)
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    if !successCodes.contains(status) {
      var message = ""
      for try await line in bytes.lines {
        message += line
      }
      throw BrokerError.chatFailed(status: status, message: message)
    }
    var stream = BenchChatStream(endToken: endToken, reference: reference.map { ($0, model) })
    for try await line in bytes.lines {
      let elapsed = start.duration(to: .now) / .seconds(1)
      if let result = try stream.consume(line, elapsed: elapsed) {
        log.notice("bench.chat_completed elapsed_s=\(elapsed, privacy: .public)")
        return result
      }
    }
    throw BrokerError.invalidStream("The chat stream ended before [DONE].")
  }

  public func unload(_ model: BenchModelSpec) {
    guard reference == nil else { return }
    guard let body = try? JSONSerialization.data(withJSONObject: ["model": model.id]) else {
      return
    }
    _ = postSync(path: "/swiftlmd/unload", body: body, timeout: unloadTimeout)
    lock.lock()
    loadedModels.remove(model.id)
    lock.unlock()
  }

  // MARK: - Errors

  public enum BrokerError: Error, CustomStringConvertible {
    case badURL
    case catalogFailed(Int)
    case chatFailed(status: Int, message: String)
    case invalidStream(String)
    case preloadFailed(model: String, message: String)
    case unavailable(String)

    public var description: String {
      switch self {
      case .catalogFailed(let status):
        return "The server rejected the /v1/models request (HTTP \(status))."
      case .unavailable(let model):
        return "The server did not list \(model) in /v1/models. Use the exact model ID."
      case let .preloadFailed(model, message):
        return "preload failed for \(model): \(message)"
      case let .chatFailed(status, message):
        return "chat failed (HTTP \(status)): \(message)"
      case .invalidStream(let message):
        return message
      case .badURL:
        return "bad URL"
      }
    }
  }

  // MARK: - HTTP helpers

  private func postSync(path: String, body: Data, timeout: TimeInterval) -> (Int, Data) {
    guard let url = URL(string: "\(brokerBase)\(path)") else { return (0, Data()) }
    var req = URLRequest(url: url, timeoutInterval: timeout)
    req.httpMethod = "POST"
    req.httpBody = body
    req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    let sem = DispatchSemaphore(value: 0)
    let box = MutableBox<(Int, Data)>((0, Data()))
    let task = session.dataTask(with: req) { data, resp, _ in
      defer { sem.signal() }
      let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
      box.value = (status, data ?? Data())
    }
    task.resume()
    _ = sem.wait(timeout: .now() + timeout + timeoutGrace)
    return box.value
  }

}

// MARK: - RejectRedirects

private final class RejectRedirects: NSObject, URLSessionTaskDelegate {
  func urlSession(
    _ session: URLSession,
    task _: URLSessionTask,
    willPerformHTTPRedirection _: HTTPURLResponse,
    newRequest _: URLRequest,
    completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    session.delegateQueue.addOperation { completionHandler(nil) }
  }
}

// MARK: - MutableBox (local duplicate to avoid cross-module visibility)

private final class MutableBox<T>: @unchecked Sendable {
  var value: T

  init(_ value: T) { self.value = value }
}
