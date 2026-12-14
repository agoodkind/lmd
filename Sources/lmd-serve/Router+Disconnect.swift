//
//  Router+Disconnect.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Hummingbird

private let log = AppLogger.logger(category: "DisconnectRoutes")

extension Router where Context == BasicRequestContext {
  // Hummingbird stops reading this connection when consumeWithCancellationOnInboundClose
  // finishes. Tell HTTP/1.1 clients before they can reuse it for another request.
  func postWithDisconnectMonitor(
    _ path: RouterPath,
    handler: @escaping @Sendable (Request, BasicRequestContext) async throws -> Response
  ) {
    post(path) { request, context async throws -> Response in
      var response = try await handler(request, context)
      response.headers[.connection] = "close"
      log.debug("http.connection_closing status=\(response.status.code, privacy: .public)")
      return response
    }
  }
}
