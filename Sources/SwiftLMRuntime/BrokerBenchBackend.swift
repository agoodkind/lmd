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
        runLabel: config.runLabel,
        warmupBatches: config.warmupBatches,
        measuredBatches: config.measuredBatches,
        sustainedSeconds: config.sustainedSeconds)
    }
  }

  private struct Catalog: Decodable {
    struct Model: Decodable {
      let id: String
    }

    let data: [Model]
  }

  private struct LoadedModel {
    let contextSize: Int?
    let seconds: TimeInterval?
    let config: [String: JSONValue]?
  }

  private struct Preload: Decodable {
    let instanceID: String?
    let loadTimeSeconds: TimeInterval?
    let loadConfig: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
      case instanceID = "instance_id"
      case loadTimeSeconds = "load_time_seconds"
      case loadConfig = "load_config"
    }
  }

  private let reference: ReferenceEngine?
  private let available: Set<String>
  public let brokerBase: String
  public let session: URLSession

  private let lock = NSLock()
  private var loadedModels: [String: LoadedModel] = [:]

  private static func benchmarkSession() -> URLSession {
    let configuration = URLSessionConfiguration.ephemeral
    let maximumConcurrency = 8
    configuration.httpMaximumConnectionsPerHost = maximumConcurrency
    log.debug("bench.session_created connections=\(maximumConcurrency, privacy: .public)")
    return URLSession(configuration: configuration)
  }

  public init(
    brokerHost: String = "localhost",
    brokerPort: Int = 5_400,
    session: URLSession? = nil
  ) {
    self.reference = nil
    self.available = []
    self.brokerBase = "http://\(brokerHost):\(brokerPort)"
    self.session = session ?? Self.benchmarkSession()
  }

  public init(reference: ReferenceEngine, port: UInt16, session: URLSession? = nil) async throws {
    let client = session ?? Self.benchmarkSession()
    let base = "http://127.0.0.1:\(port)"
    guard port > 0, let url = URL(string: "\(base)/v1/models") else { throw BrokerError.badURL }
    let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData)
    let interval = signposter.beginInterval("bench.models", id: signposter.makeSignpostID())
    defer { signposter.endInterval("bench.models", interval) }
    let (data, response) = try await client.data(for: request, delegate: RejectRedirects())
    let status = (response as? HTTPURLResponse)?.statusCode ?? 0
    guard successCodes.contains(status) else {
      throw BrokerError.catalogFailed(status)
    }
    self.available = Set(try JSONDecoder().decode(Catalog.self, from: data).data.map(\.id))
    self.reference = reference
    self.brokerBase = base
    self.session = client
  }

  // MARK: - BenchBackend

  public func loadIfNeeded(_ model: BenchModelSpec) throws {
    if reference != nil {
      guard available.contains(model.id) else { throw BrokerError.unavailable(model.id) }
      return
    }
    try lock.withLock {
      if let current = loadedModels[model.id], current.contextSize == model.contextSize { return }
      loadedModels[model.id] = try preload(model)
    }
  }

  static func preloadBody(_ model: BenchModelSpec) throws -> Data {
    var fields: [String: JSONValue] = ["model": .string(model.id)]
    if let context = model.contextSize {
      fields["context_length"] = .int(context)
      fields["echo_load_config"] = .bool(true)
    }
    return try JSONEncoder().encode(fields)
  }

  private func preload(_ model: BenchModelSpec) throws -> LoadedModel {
    let interval = signposter.beginInterval("bench.preload", id: signposter.makeSignpostID())
    defer { signposter.endInterval("bench.preload", interval) }
    let body = try Self.preloadBody(model)
    let (status, data) = requestSync(path: "/swiftlmd/preload", body: body, timeout: preloadTimeout)
    guard successCodes.contains(status) else {
      let text = String(data: data, encoding: .utf8) ?? "status \(status)"
      throw BrokerError.preloadFailed(model: model.id, message: text)
    }
    let response = try JSONDecoder().decode(Preload.self, from: data)
    let config =
      response.loadConfig ?? residentConfig(model: model.id, instance: response.instanceID)
    if let context = model.contextSize, config?["context_length"] != .int(context) {
      throw BrokerError.preloadFailed(
        model: model.id, message: "The broker did not confirm context_length \(context).")
    }
    return LoadedModel(
      contextSize: model.contextSize, seconds: response.loadTimeSeconds, config: config)
  }

  // Requesting an echo without load options would replace the resident model's settings.
  private func residentConfig(model: String, instance: String?) -> [String: JSONValue]? {
    let (status, data) = requestSync(path: "/swiftlmd/loaded", body: nil, timeout: unloadTimeout)
    guard successCodes.contains(status) else {
      log.error("bench.snapshot_unavailable status=\(status, privacy: .public)")
      return nil
    }
    do {
      let snapshot = try JSONDecoder().decode(Snapshot.self, from: data)
      var ids: Set<String> = [model]
      if let instance { ids.insert(instance) }
      let matches = snapshot.models.filter { entry in
        ids.contains(entry.id) || entry.identifier.map(ids.contains) == true
          || entry.catalogID.map(ids.contains) == true
      }
      guard matches.count == 1 else {
        log.error("bench.snapshot_unmatched model=\(model, privacy: .public)")
        return nil
      }
      return matches.first?.config
    } catch {
      log.error("bench.snapshot_invalid error=\(error, privacy: .public)")
      return nil
    }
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
    return try await streamChat(request, model: model, variant: variant)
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
    for (key, value) in variant.requestedSampling(reference: reference) {
      body[key] = value
    }
    if variant.promptCache == .cold, reference == nil {
      body["cache_salt"] = .string(UUID().uuidString)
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
    if reference == .omlx, variant.promptCache == .cold {
      request.setValue("off", forHTTPHeaderField: "X-oMLX-Cache-Store")
    }
    return request
  }

  private func streamChat(
    _ request: URLRequest, model: BenchModelSpec, variant: BenchVariant
  ) async throws -> BenchChatResult {
    let interval = signposter.beginInterval("bench.chat", id: signposter.makeSignpostID())
    defer { signposter.endInterval("bench.chat", interval) }
    let load = lock.withLock { loadedModels[model.id] }
    var stream = BenchChatStream(
      endToken: variant.endToken,
      coldPromptCache: variant.promptCache == .cold,
      reference: reference.map { ($0, model.id) },
      loadTimeSeconds: load?.seconds,
      loadConfig: load?.config,
      requestedSampling: variant.requestedSampling(reference: reference))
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
    do {
      let body = try JSONEncoder().encode(["model": model.id])
      lock.withLock {
        let (status, _) = requestSync(path: "/swiftlmd/unload", body: body, timeout: unloadTimeout)
        if !successCodes.contains(status) {
          log.error("bench.unload_failed status=\(status, privacy: .public)")
        }
        loadedModels[model.id] = nil
      }
    } catch {
      log.error("bench.unload_encoding_failed error=\(error, privacy: .public)")
    }
  }

}

// MARK: - Errors

extension BrokerBenchBackend {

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

  private func requestSync(path: String, body: Data?, timeout: TimeInterval) -> (Int, Data) {
    guard let url = URL(string: "\(brokerBase)\(path)") else { return (0, Data()) }
    var req = URLRequest(url: url, timeoutInterval: timeout)
    req.cachePolicy = .reloadIgnoringLocalCacheData
    if let body {
      req.httpMethod = "POST"
      req.httpBody = body
      req.setValue("application/json", forHTTPHeaderField: "Content-Type")
    }
    let sem = DispatchSemaphore(value: 0)
    let box = MutableBox<(Int, Data)>((0, Data()))
    let task = session.dataTask(with: req) { data, resp, _ in
      defer { sem.signal() }
      let status = (resp as? HTTPURLResponse)?.statusCode ?? 0
      box.value = (status, data ?? Data())
    }
    task.resume()
    guard sem.wait(timeout: .now() + timeout + timeoutGrace) == .success else {
      task.cancel()
      return (0, Data())
    }
    return box.value
  }

}

// MARK: - Snapshot

private struct Snapshot: Decodable {
  struct Entry: Decodable {
    let id: String
    let catalogID: String?
    let identifier: String?
    let config: [String: JSONValue]?

    enum CodingKeys: String, CodingKey {
      case id = "model_id"
      case catalogID = "catalog_id"
      case identifier
      case config = "load_config"
    }
  }

  let models: [Entry]
}

// MARK: - BenchVariant

extension BenchVariant {
  func requestedSampling(reference: BrokerBenchBackend.ReferenceEngine?) -> [String: JSONValue] {
    var fields: [String: JSONValue] = ["enable_thinking": .bool(thinking)]
    if let temperature { fields["temperature"] = .double(temperature) }
    if let topP { fields["top_p"] = .double(topP) }
    if let topK { fields["top_k"] = .int(topK) }
    if let seed { fields["seed"] = .int(seed) }
    if reference == nil, let greedy { fields["normalize_greedy"] = .bool(greedy == .normalized) }
    return fields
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
