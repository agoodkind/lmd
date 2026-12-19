//
//  InferenceMemory.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceMemory")

actor InferenceMemory {
  private(set) var minimum = Int64.max

  func watch(_ operation: @escaping @Sendable () async throws -> Void) async throws {
    minimum = try InferenceProcess.checkMemory()
    try await withThrowingTaskGroup(of: Void.self) { group in
      group.addTask(operation: operation)
      group.addTask { try await self.sample() }
      defer { group.cancelAll() }
      try await group.next()
    }
  }

  private func sample() async throws {
    for await _ in InferenceProcess.ticks(every: .milliseconds(100)) {
      let available = try InferenceProcess.checkMemory()
      minimum = min(minimum, available)
      log.debug("inference.memory_sample available_bytes=\(available, privacy: .public)")
      try Task.checkCancellation()
    }
  }
}
