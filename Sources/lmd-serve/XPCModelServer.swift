//
//  XPCModelServer.swift
//  lmd-serve
//
//  Concrete ModelServer: spawns lmd-model-host with Process, writes the spawn
//  token to its stdin, registers the token so the host listener binds the
//  dial-in session here, and exposes send/stats/shutdown. Eviction is session
//  cancel plus SIGKILL, which reclaims the child's memory.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMRuntime
import XPC

private let log = AppLogger.logger(category: "XPCModelServer")

final class XPCModelServer: ModelServer, @unchecked Sendable {
  let modelID: String
  let sizeBytes: Int64

  private let kind: BackendKind
  private let modelPath: String
  private let hostBinaryPath: String
  private let hostService: String
  private let pending: PendingSpawns<XPCModelServer>
  private let spawnToken = UUID().uuidString
  private let swiftLMBinaryPath: String?
  private let swiftLMLogPath: String?
  private let contextLength: Int?
  private let cappedModelType: String?
  private let promptLimit: Int?
  private let chatOptions: ChatLoadOptions?
  // Sampling rate forwarded to a video host so it samples frames at the rate the
  // model's preprocessor expects. nil for non-video kinds.
  private let videoSamplingFPS: Double?
  private let embeddingTuning: EmbeddingHostTuning?
  private let shutdownSeconds: Int

  private let lock = NSLock()
  private var process: Process?
  private var session: XPCSession?
  private var lastStats: BackendStats?
  private var lastMetricsSnapshot: MetricsSnapshot?
  private var readyContinuation: CheckedContinuation<Void, Error>?
  private var isReady = false
  private var exited = false
  private var stopping = false
  private let termination = AsyncStream<Void>.makeStream()
  private var streams: [UUID: AsyncThrowingStream<BackendFrame, Error>.Continuation] = [:]

  init(
    descriptor: ModelDescriptor,
    weightBytes: Int64,
    kind: BackendKind,
    hostBinaryPath: String,
    hostService: String,
    pending: PendingSpawns<XPCModelServer>,
    swiftLMBinaryPath: String? = nil,
    swiftLMLogPath: String? = nil,
    contextLength: Int? = nil,
    promptLimit: Int? = nil,
    chatOptions: ChatLoadOptions? = nil,
    videoSamplingFPS: Double? = nil,
    embeddingTuning: EmbeddingHostTuning? = nil,
    shutdownSeconds: Int = 5
  ) {
    self.modelID = descriptor.id
    self.sizeBytes = weightBytes
    self.chatOptions = chatOptions
    self.kind = kind
    self.modelPath = descriptor.path
    self.hostBinaryPath = hostBinaryPath
    self.hostService = hostService
    self.pending = pending
    self.swiftLMBinaryPath = swiftLMBinaryPath
    self.swiftLMLogPath = swiftLMLogPath
    self.contextLength = contextLength
    if kind == .chat, contextLength != nil, chatOptions?.cluster == nil {
      cappedModelType = Self.readModelType(at: descriptor.path)
    } else {
      cappedModelType = nil
    }
    self.promptLimit = promptLimit
    self.videoSamplingFPS = videoSamplingFPS
    self.embeddingTuning = embeddingTuning
    self.shutdownSeconds = shutdownSeconds
  }

  var isRunning: Bool {
    withLock {
      process?.isRunning ?? false
    }
  }

  // Runs `body` under the lock from a synchronous scope. Swift 6 forbids
  // calling NSLock.lock()/unlock() directly from an async context, so the
  // async methods funnel their critical sections through this helper.
  private func withLock<Result>(_ body: () -> Result) -> Result {
    lock.lock()
    defer { lock.unlock() }
    return body()
  }

  // Called by the host listener when a dial-in's hello token matches.
  func bind(session: XPCSession) -> Bool {
    withLock {
      guard !stopping, !exited, self.session == nil else { return false }
      self.session = session
      return true
    }
  }

  func deliver(_ frame: BackendFrame) {
    switch frame {
    case .ready:
      lock.lock()
      isReady = true
      let cont = readyContinuation
      readyContinuation = nil
      lock.unlock()
      cont?.resume()
    case let .stats(rss, active, cache, allocator):
      lock.lock()
      lastStats = BackendStats(
        rssBytes: rss, gpuActiveBytes: active, gpuCacheBytes: cache, allocator: allocator)
      lock.unlock()
    case .responseStarted(let id, _, _), .chunk(let id, _), .vectors(let id, _, _),
      .matrices(let id, _, _, _),
      .usage(let id, _, _):
      lock.lock()
      let cont = streams[id]
      lock.unlock()
      cont?.yield(frame)
    case .done(let id):
      lock.lock()
      let cont = streams.removeValue(forKey: id)
      lock.unlock()
      cont?.yield(frame)
      cont?.finish()
    case .failed(let id, _):
      lock.lock()
      let cont = streams.removeValue(forKey: id)
      lock.unlock()
      cont?.yield(frame)
      cont?.finish()
    case .metricsSnapshot(let data):
      do {
        let snapshot = try MetricsJSON.decodeSnapshot(data)
        lock.lock()
        lastMetricsSnapshot = snapshot
        lock.unlock()
      } catch {
        log.error(
          "host.metrics_snapshot_decode_failed model=\(self.modelID, privacy: .public) err=\(String(describing: error), privacy: .public)"
        )
      }
    case .hello:
      break
    }
  }

  func spawn() throws {
    try Task.checkCancellation()
    log.info("host.starting model=\(self.modelID, privacy: .public)")
    let token = spawnToken

    let proc = Process()
    if kind == .embedding {
      EmbeddingTuningResolver.configurePrecision(
        for: proc, modelType: Self.readModelType(at: modelPath))
    }
    proc.terminationHandler = { [weak self, pending] _ in
      self?.hostExited()
      pending.drop(token: token)
    }
    proc.executableURL = URL(fileURLWithPath: hostBinaryPath)
    // MLX loads its metallib relative to cwd; the host lives beside it.
    proc.currentDirectoryURL = URL(
      fileURLWithPath: (hostBinaryPath as NSString).deletingLastPathComponent)
    var arguments = [
      "--model", modelPath,
      "--kind", kind.rawValue,
      "--host-service", hostService,
    ]
    if let chatOptions {
      let encoded = try JSONEncoder().encode(chatOptions)
      guard let json = String(data: encoded, encoding: .utf8) else {
        throw ModelServerError.spawnFailed(modelID: modelID, message: "Invalid chat options")
      }
      arguments += ["--chat-options", json]
    }
    if let videoSamplingFPS {
      arguments.append(contentsOf: ["--video-sampling-fps", String(videoSamplingFPS)])
    }
    if let swiftLMBinaryPath {
      arguments.append(contentsOf: ["--swiftlm-binary", swiftLMBinaryPath])
    }
    if let swiftLMLogPath {
      arguments.append(contentsOf: ["--swiftlm-log-path", swiftLMLogPath])
    }
    if let contextLength {
      arguments.append(contentsOf: ["--context-length", String(contextLength)])
    }
    if let promptLimit {
      arguments += ["--max-prompt-tokens", String(promptLimit)]
    }
    if let embeddingTuning {
      arguments.append(contentsOf: [
        "--mlx-cache-limit-bytes", String(embeddingTuning.cacheLimitBytes),
        "--embed-slot-budget", String(embeddingTuning.slotBudget),
        "--embed-max-rows", String(embeddingTuning.maxRows),
        "--embed-priority-max-inputs", String(embeddingTuning.priorityMaxInputs),
        "--embed-priority-max-tokens", String(embeddingTuning.priorityMaxTokens),
        "--embed-slice-max-tokens", String(embeddingTuning.sliceMaxTokens),
        "--embed-priority-lane", embeddingTuning.priorityLaneEnabled ? "1" : "0",
        "--embed-max-forwards", String(embeddingTuning.maxConcurrentForwards),
      ])
    }
    proc.arguments = arguments
    try launch(proc)
  }

  private func launch(_ proc: Process) throws {
    let token = spawnToken
    let stdinPipe = Pipe()
    proc.standardInput = stdinPipe
    let writer = stdinPipe.fileHandleForWriting
    guard fcntl(writer.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    do {
      try lock.withLock {
        try Task.checkCancellation()
        guard !stopping else { throw CancellationError() }
        pending.register(token: token, server: self)
        try proc.run()
        process = proc
        // Keep stdin open after the greeting. The host treats EOF as a shutdown request.
        try writer.write(contentsOf: Data((token + "\n").utf8))
      }
    } catch {
      shutdown()
      throw ModelServerError.spawnFailed(modelID: modelID, message: "\(error)")
    }
    log.notice(
      "host.spawned model=\(self.modelID, privacy: .public) pid=\(proc.processIdentifier, privacy: .public)"
    )
  }

  func waitReady() async throws {
    try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
        withLock {
          if stopping {
            cont.resume(throwing: CancellationError())
          } else if exited {
            cont.resume(throwing: ModelServerError.sessionLost(modelID: modelID))
          } else if isReady {
            cont.resume()
          } else {
            readyContinuation = cont
          }
        }
      }
      try Task.checkCancellation()
    } onCancel: {
      self.shutdown()
    }
  }

  func waitForExit() async throws {
    var iterator = termination.stream.makeAsyncIterator()
    _ = await iterator.next()
    try Task.checkCancellation()
  }

  private func hostExited() {
    let error = ModelServerError.sessionLost(modelID: modelID)
    lock.lock()
    exited = true
    let ready = readyContinuation
    readyContinuation = nil
    let outstanding = streams
    streams.removeAll()
    session = nil
    lock.unlock()
    ready?.resume(throwing: error)
    for stream in outstanding.values { stream.finish(throwing: error) }
    termination.continuation.finish()
    log.info("host.exited model=\(self.modelID, privacy: .public)")
  }

}

// MARK: - XPCModelServer

extension XPCModelServer {
  private static func readModelType(at path: String) -> String? {
    struct Configuration: Decodable {
      let modelType: String
    }
    let directory = URL(fileURLWithPath: path)
    guard directory.hasDirectoryPath else { return nil }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
      let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
      return try decoder.decode(Configuration.self, from: data).modelType
    } catch {
      log.debug("host.cache_model_type_unavailable")
      return nil
    }
  }

  func cachePolicy(for request: PreparedChatRequest) -> RequestActivity.CachePolicy? {
    guard kind == .chat else { return nil }
    return RequestActivity.CachePolicy(
      request: request,
      options: chatOptions,
      contextLength: contextLength,
      modelType: cappedModelType)
  }

  func send(_ request: BackendRequest) -> AsyncThrowingStream<BackendFrame, Error> {
    AsyncThrowingStream { continuation in
      let id = request.requestID
      let connection: XPCSession
      do {
        connection = try lock.withLock {
          guard !exited, let session else {
            throw ModelServerError.sessionLost(modelID: modelID)
          }
          guard streams[id] == nil else {
            throw ModelServerChatError.hostFailed(message: "Duplicate request ID.")
          }
          streams[id] = continuation
          return session
        }
      } catch {
        log.error("host.stream_registration_failed request=\(id, privacy: .public)")
        continuation.finish(throwing: error)
        return
      }
      continuation.onTermination = { [weak self] reason in
        guard case .cancelled = reason else { return }
        self?.cancelRequest(id, connection: connection)
      }
      do {
        try connection.send(HostInbound.request(request))
      } catch {
        log.error(
          "host.send_failed request=\(id, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
        )
        let stream = withLock { streams.removeValue(forKey: id) }
        stream?.finish(throwing: error)
      }
    }
  }

  private func cancelRequest(_ id: UUID, connection: XPCSession) {
    // A terminal host frame may already have removed the stream.
    let stream = withLock { streams.removeValue(forKey: id) }
    guard stream != nil else { return }
    do {
      try connection.send(HostInbound.control(.cancel(id)))
      log.debug("host.cancel_sent request=\(id, privacy: .public)")
    } catch {
      log.error(
        "host.cancel_failed request=\(id, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
    }
  }

  func stats() -> BackendStats {
    guard let reportedMemory else {
      log.debug("host.memory_pending model=\(self.modelID, privacy: .public)")
      return BackendStats(rssBytes: 0, gpuActiveBytes: 0, gpuCacheBytes: 0)
    }
    return reportedMemory
  }

  var reportedMemory: BackendStats? {
    withLock { lastStats }
  }

  func metricsSnapshot() -> MetricsSnapshot? {
    withLock { lastMetricsSnapshot }
  }

  // Forward a battery throttle level to the host as an out-of-band control
  // message. Best-effort: a missing or failed session is logged and dropped,
  // since the next spawn inherits the level and a throttle change is not a
  // request whose failure the caller can act on.
  func applyPowerThrottle(_ level: ThrottleLevel) {
    let session = withLock { self.session }
    guard let session else {
      log.notice(
        "host.power_throttle_no_session model=\(self.modelID, privacy: .public) level=\(level.rawValue, privacy: .public)"
      )
      return
    }
    do {
      try session.send(HostInbound.control(.applyPowerThrottle(level)))
    } catch {
      log.error(
        "host.power_throttle_send_failed model=\(self.modelID, privacy: .public) err=\(String(describing: error), privacy: .public)"
      )
    }
  }

  func shutdown() {
    _ = beginShutdown()
  }

  func beginShutdown() -> Task<Void, Never>? {
    lock.lock()
    stopping = true
    let ready = readyContinuation
    readyContinuation = nil
    let outstanding = streams
    streams.removeAll()
    let proc = process
    let connection = session
    session = nil
    process = nil
    lock.unlock()
    pending.drop(token: spawnToken)
    ready?.resume(throwing: CancellationError())
    for stream in outstanding.values {
      stream.finish(throwing: ModelServerError.sessionLost(modelID: modelID))
    }
    connection?.cancel(reason: "evicted")
    guard let proc, proc.isRunning else {
      log.notice("host.shutdown model=\(self.modelID, privacy: .public)")
      return nil
    }
    proc.terminate()
    // Grace window: the helper's SIGTERM handler reaps its SwiftLM child and
    // exits. Only SIGKILL if it overstays. Run off the actor so teardown never
    // blocks. Check the original process before signaling its PID after the grace period.
    let pid = proc.processIdentifier
    let modelID = self.modelID
    let grace = TimeInterval(shutdownSeconds)
    return Task {
      let deadline = Date().addingTimeInterval(grace)
      while proc.isRunning, Date() < deadline {
        try? await Task.sleep(nanoseconds: 100_000_000)
      }
      if proc.isRunning {
        kill(pid, SIGKILL)
        log.notice("host.shutdown_sigkill model=\(modelID, privacy: .public)")
      }
      log.notice("host.shutdown model=\(modelID, privacy: .public)")
    }
  }
}
