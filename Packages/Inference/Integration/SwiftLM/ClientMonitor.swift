//
//  ClientMonitor.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import HTTPTypes
import Hummingbird
import LMDServing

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
