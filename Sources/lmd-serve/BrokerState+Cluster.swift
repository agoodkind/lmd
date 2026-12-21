//
//  BrokerState+Cluster.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport
import SwiftLMControl
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterBroker")
private let signposter = AppLogger.signposter(category: "Performance")

extension BrokerState {
  // Worker startup must leave XPC free to receive an unload while a peer connects.
  func clusterLoad(id: UUID, request: ModelLoadRequest) async throws -> BrokerResponse {
    guard request.chat?.cluster != nil else {
      throw BrokerError(kind: .invalidRequest, message: "Specify a cluster inventory.")
    }
    do {
      let loaded = try await performModelLoad(state: self, request: request, allowCluster: true)
      return .clusterJSON(id, try JSONEncoder().encode(loaded))
    } catch let error as ModelRouter.RouteError {
      let failure = chatRouteErrorPayload(error, modelDisplayName: request.model)
      throw BrokerError(kind: .launchFailed, message: failure.message)
    }
  }

  func clusterReply(id: UUID, model: String, prompts: [[Int32]]) async -> BrokerResponse {
    let interval = signposter.beginInterval("ClusterBatch", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterBatch", interval) }
    guard let descriptor = resolve(id: model), descriptor.kind == .chat else {
      let error = BrokerError(kind: .modelNotFound, message: "Select a loaded cluster model.")
      return .clusterError(id, error)
    }
    // Client IDs are unique only within the originating XPC session.
    let requestID = UUID()
    let server: any ModelServer
    do {
      server = try await router.routeAndBegin(descriptor, requestID: requestID, cluster: true)
    } catch let error as ModelRouter.RouteError {
      let reason: String
      if case .loadConfigConflict = error {
        reason = "Load this model with lmd load --cluster before generating tokens."
      } else {
        reason = chatRouteErrorPayload(error, modelDisplayName: descriptor.displayName).message
      }
      return .clusterError(id, BrokerError(kind: .notConfigured, message: reason))
    } catch {
      log.error("cluster.admission_failed id=\(id.uuidString, privacy: .public)")
      let failure = BrokerError(kind: .notConfigured, message: error.localizedDescription)
      return .clusterError(id, failure)
    }

    let request = BackendRequest(
      requestID: requestID,
      kind: .chat,
      openAIBody: Data(),
      stream: false,
      clusterPrompts: prompts)
    let reply: BrokerResponse
    var interrupted = false
    do {
      try Task.checkCancellation()
      reply = try await Self.receiveBatch(
        id: requestID, client: id, frames: server.send(request))
    } catch {
      interrupted = true
      log.error("cluster.request_failed id=\(id.uuidString, privacy: .public)")
      let failure =
        (error as? BrokerError)
        ?? BrokerError(kind: .internalError, message: error.localizedDescription)
      reply = .clusterError(id, failure)
    }
    await router.clusterDone(
      modelID: descriptor.id, server: server, requestID: requestID, interrupted: interrupted)
    return reply
  }

  static func receiveBatch(
    id: UUID, client: UUID, frames: AsyncThrowingStream<BackendFrame, Error>
  ) async throws -> BrokerResponse {
    var data = Data()
    for try await frame in frames {
      switch frame {
      case let .chunk(requestID, bytes) where requestID == id:
        guard bytes.count <= ClusterLoadOptions.maximumLineBytes - data.count else {
          throw BrokerError(kind: .capacityExceeded, message: "The cluster reply is too large.")
        }
        data.append(bytes)
      case .done(let requestID) where requestID == id && !data.isEmpty:
        return .clusterJSON(client, data)
      case let .failed(requestID, message) where requestID == id:
        return .clusterError(client, BrokerError(kind: .invalidRequest, message: message))
      default:
        throw BrokerError(kind: .internalError, message: "Unexpected cluster reply.")
      }
    }
    try Task.checkCancellation()
    throw BrokerError(kind: .internalError, message: "The cluster exited without a reply.")
  }
}
