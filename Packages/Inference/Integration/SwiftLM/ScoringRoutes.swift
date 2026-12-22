//
//  ScoringRoutes.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import LMDServing
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "ScoringRoutes")

extension ScoringBackend {
  static func decision(in container: ModelContainer) async throws -> Self? {
    try await decision(in: container) { textOnlyContinuationState() }
  }
}

// MARK: - ScoringRoutes

struct ScoringRoutes {
  typealias Backend = ScoringBackend

  let backend: Backend
  let config: ServerConfig
  let semaphore: AsyncSemaphore
  let stats: ServerStats

  func register(on router: Router<ConnectionRequestContext>) {
    for path in ["/v1/rerank", "/v1/judgments", "/v1/systemone"] {
      router.post(RouterPath(path)) { request, context -> Response in
        try await monitorClient(request) { request in
          try await cancellingOnClientDisconnect(context.channel) {
            try await handle(request)
          }
        }
      }
    }
  }

  private func handle(_ request: Request) async throws -> Response {
    let path = request.uri.path
    let systemOne = path == "/v1/systemone"
    var headers = jsonHeaders()
    if systemOne, let field = HTTPField.Name("x-typesafe-request-id") {
      headers[field] = UUID().uuidString
    }
    do {
      let data = try await collectBody(request)
      if systemOne { try backend.validateDecisionAudio(data) }
      let slot = try await acquireGenerationSlot(semaphore: semaphore, stats: stats)
      defer { slot.release() }
      try Task.checkCancellation()
      try config.experts?.throwIfFailed()
      let limit = [config.ctxSize, config.maxPromptTokens].compactMap(\.self).min()
      var options = ScoringOptions(
        modelID: config.modelId,
        limit: limit,
        prefillSize: config.prefillSize
      )
      options.imagesAllowed = config.isVision
      options.stateFormat = config.stateFormat
      options.attentionFormat = config.attentionFormat
      let operation: ScoringOperation =
        path == "/v1/rerank" ? .rerank : (systemOne ? .systemOne : .judgment)
      let body = try await backend.score(data, operation: operation, options: options)
      try config.experts?.throwIfFailed()
      return Response(
        status: .ok,
        headers: headers,
        body: .init(byteBuffer: ByteBuffer(bytes: body))
      )
    } catch let error as ScoringContextLimit {
      return try contextLimit(error.message, headers: headers)
    } catch let error as DecodingError {
      if !systemOne { return invalidRequestResponse(error) }
      return try invalid(ScoringError("body", "Invalid System One request."), systemOne: true)
    } catch let error as ScoringError {
      return try invalid(error, systemOne: systemOne)
    } catch let error as RerankerError {
      return try invalid(ScoringError("documents", error.localizedDescription), systemOne: false)
    } catch {
      return Response(
        status: .internalServerError,
        headers: headers,
        body: .init(byteBuffer: ByteBuffer(string: errorJSON(error)))
      )
    }
  }

  private func contextLimit(_ message: String, headers: HTTPFields) throws -> Response {
    let data = try JSONEncoder().encode(["detail": message])
    return Response(
      status: .contentTooLarge,
      headers: headers,
      body: .init(byteBuffer: ByteBuffer(bytes: data))
    )
  }

  private func invalid(_ error: ScoringError, systemOne: Bool) throws -> Response {
    let body: [String: JSONValue]
    if systemOne {
      body = [
        "detail": .array([
          .object([
            "loc": .array([.string("body"), .string(error.field)]),
            "msg": .string(error.message), "type": .string("value_error"),
          ])
        ])
      ]
    } else {
      body = [
        "error": .object([
          "message": .string(error.message), "type": .string("invalid_request_error"),
          "param": .string(error.field),
        ])
      ]
    }
    let bytes = try JSONEncoder().encode(body)
    return Response(
      status: systemOne ? .unprocessableContent : .badRequest,
      headers: jsonHeaders(),
      body: .init(byteBuffer: ByteBuffer(bytes: bytes))
    )
  }
}
