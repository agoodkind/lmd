//
//  ClientMonitor.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import LMDServing
import NIOCore

private let log = AppLogger.logger(category: "ClientMonitor")

func monitorClient(
  _ request: Request, operation: @escaping @Sendable (Request) async throws -> Response
) async throws -> Response {
  try await ClientStreamMonitor.response { deliver in
    try await request.body.consumeWithCancellationOnInboundClose { body in
      var input = request
      input.body = body
      var response = try await operation(input)
      response.headers[.connection] = "close"
      await deliver(response)
    }
  }
}

func registerCompletionRoutes(
  _ router: Router<ConnectionRequestContext>,
  paths: [String],
  bodyLimit: Int? = nil,
  handle: @escaping @Sendable (Request, Data, any Channel) async throws -> Response
) {
  for path in paths {
    router.post(RouterPath(path)) { request, context -> Response in
      do {
        return try await monitorClient(request) { input in
          let body = try await collectBody(input, limit: bodyLimit)
          return try await handle(input, body, context.channel)
        }
      } catch {
        return Response(
          status: .internalServerError,
          headers: jsonHeaders(),
          body: .init(byteBuffer: ByteBuffer(string: errorJSON(error))))
      }
    }
  }
}
