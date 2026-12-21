//
//  BrokerState+PromptCache.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import LMDServeSupport
import SwiftLMControl

private let log = AppLogger.logger(category: "PromptCacheRoutes")
private let signposter = AppLogger.signposter()

func registerPromptCacheRoutes(on router: Router<BasicRequestContext>, state: BrokerState) {
  router.get("/swiftlmd/prompt-cache") { request, _ async -> Response in
    await cacheResponse(request, state: state, clear: false)
  }
  router.delete("/swiftlmd/prompt-cache") { request, _ async -> Response in
    await cacheResponse(request, state: state, clear: true)
  }
}

private func cacheResponse(_ request: Request, state: BrokerState, clear: Bool) async -> Response {
  guard let model = request.uri.queryParameters.get("model"), !model.isEmpty else {
    return errorResponse(
      status: .badRequest, message: "Provide a model ID.", type: "invalid_request_error")
  }
  do {
    let body = try await state.manageCache(model: model, clear: clear)
    return Response(
      status: .ok,
      headers: [.contentType: "application/json", .cacheControl: "no-store"],
      body: .init(byteBuffer: ByteBuffer(data: body)))
  } catch let error as BrokerError {
    let status: HTTPResponse.Status = error.kind == .modelNotFound ? .notFound : .serviceUnavailable
    return errorResponse(status: status, message: error.message, type: error.kind.rawValue)
  } catch {
    log.error("cache.host_failed model=\(model, privacy: .public)")
    return errorResponse(
      status: .serviceUnavailable, message: "The model host did not answer.", type: "cache_error")
  }
}

// MARK: - BrokerState

extension BrokerState {
  func cacheReply(model: String, clear: Bool) async -> BrokerResponse {
    do {
      return .promptCacheJSON(try await manageCache(model: model, clear: clear))
    } catch let error as BrokerError {
      return .error(error)
    } catch {
      log.error("cache.host_failed model=\(model, privacy: .public)")
      return .error(BrokerError(kind: .internalError, message: "The model host did not answer."))
    }
  }

  func manageCache(model: String, clear: Bool) async throws -> Data {
    let span = signposter.beginInterval("cache.manage", id: signposter.makeSignpostID())
    defer { signposter.endInterval("cache.manage", span) }
    let profile = try profiles.resolve(model, lookup: resolve(id:))
    let id = profile?.modelID ?? model
    guard let descriptor = hostServers.descriptor(for: id) ?? aliasStore.resolve(id),
      let server = await router.residentChat(modelID: descriptor.id)
    else {
      throw BrokerError(kind: .modelNotFound, message: "Chat model \(model) is not loaded.")
    }
    let result = try await promptCacheResult(server: server, action: clear ? .clear : .inspect)
    let success = 200
    guard case .buffered(success, _, let body) = result else {
      throw BrokerError(kind: .internalError, message: "The model host rejected the cache request.")
    }
    log.notice("cache.handled model=\(id, privacy: .public) clear=\(clear, privacy: .public)")
    return body
  }
}
