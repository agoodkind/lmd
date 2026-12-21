//
//  BrokerClient.swift
//  SwiftLMControl
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//
//  Async client for the broker's XPC control surface. Wraps `XPCSession`
//  with a typed Codable request/response API that mirrors `BrokerRequest`
//  and `BrokerResponse`.
//
//  Transport: the LaunchAgent registers `io.goodkind.lmd.control` as a
//  Mach service, so a fresh `XPCSession` either connects to a running
//  daemon or causes launchd to demand-start one. There is no port to
//  configure and no LMD_HOST/LMD_PORT to drift.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMRuntime
import XPC

private let log = AppLogger.logger(category: "BrokerClient")

// MARK: - Errors

public enum BrokerClientError: Error, Sendable {
  case sessionUnavailable(message: String)
  case unexpectedResponse(message: String)
  case streamFailed(message: String)
}

// MARK: - Client

/// Send Codable messages to the broker over XPC.
///
/// Threading: the underlying `XPCSession` is itself thread-safe (FIFO
/// per Apple docs), so this is a `final class` rather than an actor to
/// avoid extra hops on the hot path. Each public method awaits via a
/// continuation; concurrent calls are serialized inside XPC.
public final class BrokerClient: @unchecked Sendable {
  private let session: XPCSession
  private let clusterReplies = ClusterReplies()
  private let pullDelegate: PullEventDelegate
  private let eventDelegate: BrokerEventDelegate

  /// Create and activate a session bound to the broker Mach service.
  ///
  /// Throws `BrokerClientError.sessionUnavailable` when launchd cannot
  /// locate the service (most often: the LaunchAgent plist is not
  /// installed or has not been bootstrapped).
  public init(serviceName: String = brokerXPCServiceName) throws {
    self.pullDelegate = PullEventDelegate()
    self.eventDelegate = BrokerEventDelegate()
    let pullDelegate = self.pullDelegate
    let eventDelegate = self.eventDelegate
    let batches = clusterReplies
    // The session multiplexes one request/reply RPC stream and, for
    // pulls, a server-initiated message stream that flows back through
    // the incomingMessageHandler. The decodable-handler overload
    // requires the closure to return `(any Encodable)?`; we never
    // respond from the client side, so always return nil.
    do {
      self.session = try XPCSession(
        machService: serviceName,
        incomingMessageHandler: { (response: BrokerResponse) -> (any Encodable)? in
          batches.deliver(response)
          pullDelegate.deliver(response)
          eventDelegate.deliver(response)
          return nil
        },
        cancellationHandler: { reason in
          batches.disconnected()
          pullDelegate.cancel(reason: String(describing: reason))
          eventDelegate.cancel(reason: String(describing: reason))
        }
      )
    } catch {
      log.error(
        "client.session_unavailable service=\(serviceName, privacy: .public) err=\(String(describing: error), privacy: .public)"
      )
      throw BrokerClientError.sessionUnavailable(message: "\(error)")
    }
    log.info("client.session_opened service=\(serviceName, privacy: .public)")
  }

  deinit {
    cancelOnce()
  }

  /// Explicitly tear down the underlying XPC session. Safe to call
  /// multiple times. CLI subcommands should `defer client.close()`
  /// before `exit(...)` so the session is cancelled on a known
  /// thread, not during process teardown where deinit ordering
  /// against libxpc's worker queues is unspecified.
  public func close() {
    cancelOnce()
  }

  private func cancelOnce() {
    guard clusterReplies.disconnected() else { return }
    session.cancel(reason: "client closed")
    log.info("client.session_closed")
  }

  // MARK: - Simple RPCs

  public func health() async throws {
    let reply = try await sendForReply(.health)
    try expectOK(reply)
  }

  public func loaded() async throws -> LoadedSnapshot {
    let reply = try await sendForReply(.loaded)
    switch reply {
    case .loaded(let snapshot):
      return snapshot
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected .loaded, got \(reply)")
    }
  }

  public func preload(model: String) async throws -> ModelLoadResponse {
    try await preload(request: ModelLoadRequest(model: model))
  }

  public func preload(request: ModelLoadRequest) async throws -> ModelLoadResponse {
    if request.chat?.cluster != nil {
      let id = UUID()
      let data = try await clusterCall(id, request: .clusterLoad(id: id, request: request))
      return try JSONDecoder().decode(ModelLoadResponse.self, from: data)
    }
    let reply = try await sendForReply(.preload(request: request))
    switch reply {
    case .preloaded(let response):
      return response
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected .preloaded, got \(reply)")
    }
  }

  public func unload(model: String) async throws -> ModelUnloadResponse {
    try await unload(request: ModelUnloadRequest(model: model))
  }

  public func unload(request: ModelUnloadRequest) async throws -> ModelUnloadResponse {
    let reply = try await sendForReply(.unload(request: request))
    switch reply {
    case .unloaded(let response):
      return response
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected .unloaded, got \(reply)")
    }
  }

  public func clusterInfer(model: String, prompts: [[Int32]]) async throws -> Data {
    let id = UUID()
    return try await clusterCall(id, request: .clusterInfer(id: id, model: model, prompts: prompts))
  }

  private func clusterCall(_ id: UUID, request: BrokerRequest) async throws -> Data {
    try Task.checkCancellation()
    return try await clusterReplies.request(
      id,
      send: { acknowledge in
        try self.session.send(request) { (result: Result<BrokerResponse, Error>) in
          acknowledge(result)
        }
      },
      cancel: { try self.session.send(BrokerRequest.cancelCluster(id)) })
  }

  public func embed(model: String, inputs: [String]) async throws -> [[Float]] {
    guard case .vectors(let vectors) = try await embedOutput(model: model, inputs: inputs) else {
      throw BrokerClientError.unexpectedResponse(
        message: "This model returns matrices. Use embedOutput to read its embeddings.")
    }
    return vectors
  }

  public func embedOutput(model: String, inputs: [String]) async throws -> EmbeddingOutput {
    let reply = try await sendForReply(.embed(model: model, inputs: inputs))
    switch reply {
    case .embeddings(let vectors):
      return .vectors(vectors)
    case .embeddingMatrices(let matrices):
      return .matrices(matrices)
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "Expected embedding output.")
    }
  }

  /// Fetch the merged broker metrics snapshot as JSON bytes (same shape as the
  /// `/swiftlmd/metrics` HTTP route), so first-party clients read perf/trace
  /// state over XPC with no port to configure.
  public func metrics() async throws -> Data {
    let reply = try await sendForReply(.metrics)
    switch reply {
    case .metricsJSON(let data):
      return data
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected .metricsJSON, got \(reply)")
    }
  }

  public func promptCache(model: String, clear: Bool) async throws -> Data {
    let reply = try await sendForReply(.promptCache(model: model, clear: clear))
    switch reply {
    case .promptCacheJSON(let data):
      return data
    case .error(let error):
      throw error
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected prompt cache metadata")
    }
  }

  // MARK: - Streaming events

  /// Subscribe to broker lifecycle events. The stream includes a
  /// backfill from the shared bus plus live events until the broker
  /// connection closes.
  public func events() -> AsyncThrowingStream<BrokerEvent, Error> {
    let stream = eventDelegate.makeStream()
    do {
      try sendRequest(.events) { [weak self] result in
        guard let self else { return }
        switch result {
        case .success(let response):
          switch response {
          case .ok:
            return
          case .error(let err):
            eventDelegate.fail(err)
          default:
            eventDelegate.fail(
              BrokerError(kind: .internalError, message: "unexpected start response: \(response)")
            )
          }
        case .failure(let err):
          eventDelegate.fail(BrokerError(kind: .internalError, message: "\(err)"))
        }
      }
    } catch {
      eventDelegate.fail(BrokerError(kind: .internalError, message: "\(error)"))
    }
    return stream
  }

  // MARK: - Streaming pull

  public func searchHub(
    query: String, format: HubSelection.Format?, draftsOnly: Bool, limit: Int
  ) async throws -> [HubSelection.Match] {
    let reply = try await sendForReply(
      .searchHub(query: query, format: format, draftsOnly: draftsOnly, limit: limit))
    switch reply {
    case .hubMatches(let matches):
      return matches
    case .error(let error):
      throw error
    default:
      throw BrokerClientError.unexpectedResponse(message: "Expected Hugging Face search results.")
    }
  }

  /// Start a model pull and yield each progress event. The stream
  /// terminates with `pullCompleted` (success) or throws on `error`.
  ///
  /// The broker sends frames as server-initiated messages on the same
  /// session, decoded by `pullDelegate`. The initial `sendForReply`
  /// receives an immediate `.ok` ack so the client knows the session is
  /// live before it starts awaiting frames.
  public func pull(
    slug: String, selection: HubSelection? = nil
  ) -> AsyncThrowingStream<PullEvent, Error> {
    let stream = pullDelegate.makeStream()
    log.notice("client.pull_started slug=\(slug, privacy: .public)")
    do {
      let request =
        selection.map { BrokerRequest.pullSelected(slug: slug, selection: $0) }
        ?? .pullStart(slug: slug)
      try sendRequest(request) { [weak self] result in
        switch result {
        case .success(let response):
          if case .error(let err) = response {
            self?.pullDelegate.fail(err)
          }
        case .failure(let err):
          self?.pullDelegate.fail(BrokerError(kind: .pullFailed, message: "\(err)"))
        }
      }
    } catch {
      log.error(
        "client.pull_send_failed slug=\(slug, privacy: .public) err=\(String(describing: error), privacy: .public)"
      )
      pullDelegate.fail(BrokerError(kind: .pullFailed, message: "\(error)"))
    }
    return stream
  }

  // MARK: - Internals

  private func sendRequest(
    _ request: BrokerRequest, reply: @escaping @Sendable (Result<BrokerResponse, Error>) -> Void
  ) throws {
    try clusterReplies.sendWhenOpen {
      try session.send(request) { (result: Result<BrokerResponse, Error>) in reply(result) }
    }
  }

  private func sendForReply(_ request: BrokerRequest) async throws -> BrokerResponse {
    try await withCheckedThrowingContinuation { continuation in
      do {
        try sendRequest(request) { (result: Result<BrokerResponse, Error>) in
          switch result {
          case .success(let response):
            continuation.resume(returning: response)
          case .failure(let err):
            continuation.resume(throwing: err)
          }
        }
      } catch {
        continuation.resume(throwing: error)
      }
    }
  }

  private func expectOK(_ response: BrokerResponse) throws {
    switch response {
    case .ok:
      return
    case .error(let err):
      throw err
    default:
      throw BrokerClientError.unexpectedResponse(message: "expected .ok, got \(response)")
    }
  }
}

// MARK: - Pull event fanout

/// Routes server-initiated `BrokerResponse.pullEvent` messages into the
/// most recent `AsyncThrowingStream` returned by `pull(slug:)`.
///
/// One pull at a time per `BrokerClient`; calling `pull` again replaces
/// the active continuation. That matches the CLI use case (one
/// foreground pull) and avoids the bookkeeping of multiplexing pulls
/// over a single session.
private final class PullEventDelegate: @unchecked Sendable {
  private let queue = DispatchQueue(label: "io.goodkind.lmd.brokerclient.pull")
  private var continuation: AsyncThrowingStream<PullEvent, Error>.Continuation?

  func makeStream() -> AsyncThrowingStream<PullEvent, Error> {
    AsyncThrowingStream { cont in
      queue.sync {
        continuation?.finish()
        continuation = cont
      }
    }
  }

  func deliver(_ response: BrokerResponse) {
    queue.sync {
      switch response {
      case .pullEvent(let event):
        continuation?.yield(event)
      case .pullCompleted:
        continuation?.finish()
        continuation = nil
      case .error(let err):
        continuation?.finish(throwing: err)
        continuation = nil
      case .event, .clusterJSON, .clusterError:
        return
      default:
        // Reply-handler RPCs (loaded/embeddings/etc.) are delivered
        // through the per-message reply continuation, not here. Anything
        // that lands in this branch is a server bug or a stale stream.
        log.fault(
          "client.unexpected_streamed_response type=\(String(describing: response), privacy: .public)"
        )
      }
    }
  }

  func fail(_ err: BrokerError) {
    queue.sync {
      continuation?.finish(throwing: err)
      continuation = nil
    }
  }

  func cancel(reason: String) {
    queue.sync {
      continuation?.finish(
        throwing: BrokerError(kind: .internalError, message: "session canceled: \(reason)"))
      continuation = nil
    }
  }
}

// MARK: - Broker event fanout

/// Routes server-initiated `BrokerResponse.event` messages into the latest
/// event stream returned by `events()`.
private final class BrokerEventDelegate: @unchecked Sendable {
  private let queue = DispatchQueue(label: "io.goodkind.lmd.brokerclient.events")
  private var continuation: AsyncThrowingStream<BrokerEvent, Error>.Continuation?

  func makeStream() -> AsyncThrowingStream<BrokerEvent, Error> {
    AsyncThrowingStream { cont in
      queue.sync {
        continuation?.finish()
        continuation = cont
      }
    }
  }

  func deliver(_ response: BrokerResponse) {
    queue.sync {
      switch response {
      case .event(let event):
        continuation?.yield(event)
      default:
        break
      }
    }
  }

  func fail(_ err: BrokerError) {
    queue.sync {
      continuation?.finish(throwing: err)
      continuation = nil
    }
  }

  func cancel(reason: String) {
    queue.sync {
      continuation?.finish(
        throwing: BrokerError(kind: .internalError, message: "session canceled: \(reason)"))
      continuation = nil
    }
  }
}
