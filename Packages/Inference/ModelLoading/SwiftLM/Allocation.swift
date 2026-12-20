//
//  Allocation.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import MLX
import NIOCore

private let log = AppLogger.logger(category: "Allocation")

private struct Allocation: Encodable {
  let activeBytes: Int
  let cacheBytes: Int
  let peakBytes: Int
  let loadPeakBytes: Int
  let limitBytes: Int
  let reasoning: ReasoningCapabilities?
}

// MARK: - registerAllocatorRoute

func registerAllocatorRoute(
  _ router: Router<ConnectionRequestContext>, loadPeakBytes: Int, reasoning: ReasoningCapabilities?
) {
  router.get("/swiftlmd/memory") { _, _ async throws -> Response in
    let stats = Memory.snapshot()
    let reading = Allocation(
      activeBytes: stats.activeMemory,
      cacheBytes: stats.cacheMemory,
      peakBytes: stats.peakMemory,
      loadPeakBytes: loadPeakBytes,
      limitBytes: Memory.memoryLimit,
      reasoning: reasoning)
    let data = try JSONEncoder().encode(reading)
    return Response(
      status: .ok, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: data)))
  }
}
