//
//  ClusterHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ClusterHost")

protocol ClusterConnection: Sendable {
  func start(onExit: @escaping @Sendable () -> Void) async throws -> ClusterReady
  func exchange(_ line: Data) async throws -> Data
  func shutdown() async
  func residentBytes() throws -> Int64
}

// MARK: - ClusterHostError

struct ClusterHostError: LocalizedError, Sendable {
  let errorDescription: String?

  init(_ message: String) {
    errorDescription = message
  }
}

// MARK: - ClusterHost

actor ClusterHost: ResidentChatHost {
  private enum Phase {
    case initial
    case loading
    case ready
    case serving
    case stopped
  }

  private let coordinator: any ClusterConnection
  private let options: ClusterLoadOptions
  private let contextLength: Int?
  private let unavailable: @Sendable () -> Void
  private var phase = Phase.initial
  private var model: ClusterReady?
  private var disconnected = false

  init(
    coordinator: any ClusterConnection,
    options: ClusterLoadOptions,
    contextLength: Int?,
    unavailable: @escaping @Sendable () -> Void
  ) {
    self.coordinator = coordinator
    self.options = options
    self.contextLength = contextLength
    self.unavailable = unavailable
  }

  func load() async throws {
    guard phase == .initial else { throw ClusterHostError("Cannot start this cluster again.") }
    phase = .loading
    do {
      let ready = try await coordinator.start { [weak self] in
        Task { await self?.coordinatorExited() }
      }
      try Task.checkCancellation()
      guard phase == .loading, !disconnected, ready.contextLength > 0, ready.vocabularySize > 0,
        !ready.workerPIDs.isEmpty, (contextLength ?? ready.contextLength) > 0,
        options.maxTokens > 0,
        options.stopToken.allSatisfy({ $0 >= 0 && $0 < ready.vocabularySize })
      else { throw ClusterHostError("Check the cluster context, vocabulary and stop tokens.") }
      model = ready
      phase = .ready
      log.notice("cluster.ready workers=\(ready.workerPIDs.count, privacy: .public)")
    } catch {
      await shutdown()
      throw error
    }
  }

  func shutdown() async {
    phase = .stopped
    model = nil
    await coordinator.shutdown()
  }

  private func coordinatorExited() async {
    disconnected = true
    // During an exchange the request must receive its terminal error before the host exits.
    if phase == .serving {
      await coordinator.shutdown()
      return
    }
    guard phase == .ready else { return }
    await shutdown()
    unavailable()
  }

  func stats() async -> BackendStats? {
    guard phase == .ready || phase == .serving else { return nil }
    do {
      let rss = try coordinator.residentBytes()
      return BackendStats(rssBytes: rss, gpuActiveBytes: 0, gpuCacheBytes: 0)
    } catch {
      log.error("cluster.memory_unavailable")
      if error is ClusterHostError { await coordinatorExited() }
      return nil
    }
  }

  private func encode(_ request: BackendRequest, model: ClusterReady) throws -> Data {
    guard request.kind == .chat, request.cacheAction == nil, request.endpointPath == nil,
      !request.stream, request.openAIBody.isEmpty, request.headers.isEmpty,
      let prompts = request.clusterPrompts, !prompts.isEmpty,
      prompts.count <= options.maximumBatchSize
    else { throw ClusterHostError("Provide a nonempty cluster batch within the response limit.") }
    let capacity = min(contextLength ?? model.contextLength, model.contextLength)
    for prompt in prompts {
      try Task.checkCancellation()
      guard !prompt.isEmpty, prompt.count <= capacity,
        prompt.allSatisfy({ $0 >= 0 && $0 < model.vocabularySize })
      else { throw ClusterHostError("Check each cluster prompt length and token ID.") }
    }
    var line = try JSONEncoder().encode(prompts)
    guard line.count <= ClusterLoadOptions.maximumLineBytes else {
      throw ClusterHostError("The encoded batch exceeds the cluster input limit.")
    }
    let newline: UInt8 = 10
    line.append(newline)
    return line
  }

  func serve(
    _ request: BackendRequest, send: @escaping @Sendable (BackendFrame) -> Void
  ) async {
    let id = request.requestID
    let reject: @Sendable (String) -> Void = { message in
      send(.failed(requestID: id, message: message))
    }
    guard phase == .ready, let model else {
      reject("The cluster is busy or unavailable.")
      return
    }
    let line: Data
    do {
      line = try encode(request, model: model)
      try Task.checkCancellation()
    } catch {
      log.error("cluster.request_rejected id=\(id.uuidString, privacy: .public)")
      reject(Task.isCancelled ? "Cluster request canceled." : error.localizedDescription)
      return
    }
    phase = .serving
    do {
      let reply = try await coordinator.exchange(line)
      try Task.checkCancellation()
      guard phase == .serving, !disconnected else { throw CancellationError() }
      send(.chunk(requestID: id, data: reply))
      phase = .ready
      send(.done(requestID: id))
    } catch {
      reject(Task.isCancelled ? "Cluster request canceled." : "Cluster inference failed.")
      guard phase == .serving else { return }
      await shutdown()
      unavailable()
    }
  }
}
