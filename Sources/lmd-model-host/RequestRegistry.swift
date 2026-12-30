//
//  RequestRegistry.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "RequestRegistry")

// MARK: - RequestHost

protocol RequestHost: Actor {
  func serve(_ request: BackendRequest, send: @escaping @Sendable (BackendFrame) -> Void) async
}

// MARK: - EmbeddingHost

extension EmbeddingHost: RequestHost {
  func serve(_ request: BackendRequest, send: @Sendable (BackendFrame) -> Void) async {
    for frame in await frames(for: request) {
      send(frame)
    }
  }
}

// MARK: - VideoHost

extension VideoHost: RequestHost {}

// MARK: - RequestRegistry

/// The XPC handler registers each task synchronously before it accepts a cancellation.
final class RequestRegistry: @unchecked Sendable {
  private let lock = NSLock()
  private var tasks: [UUID: Task<Void, Never>] = [:]

  @discardableResult
  func start(
    _ request: BackendRequest,
    host: any RequestHost,
    send: @escaping @Sendable (BackendFrame) -> Void,
    complete: @escaping @Sendable () -> Void
  ) -> Task<Void, Never>? {
    let id = request.requestID
    return lock.withLock {
      guard tasks[id] == nil else {
        log.error("host.duplicate_request request=\(id, privacy: .public)")
        return nil
      }
      let task = Task {
        defer { complete() }
        await host.serve(request) { frame in
          // Release the ID before sending the terminal reply. The host can still sample
          // allocator statistics while a subsequent turn uses the same ID.
          switch frame {
          case .done, .failed:
            self.finish(id)
          default:
            break
          }
          send(frame)
        }
      }
      tasks[id] = task
      log.debug("host.registered request=\(id, privacy: .public)")
      return task
    }
  }

  @discardableResult
  func cancel(_ id: UUID) -> Bool {
    // Cancellation can run handlers synchronously. Release the registry lock first.
    guard let task = lock.withLock({ tasks[id] }) else { return false }
    task.cancel()
    log.debug("host.cancelled request=\(id, privacy: .public)")
    return true
  }

  private func finish(_ id: UUID) {
    _ = lock.withLock { tasks.removeValue(forKey: id) }
    log.debug("host.unregistered request=\(id, privacy: .public)")
  }
}
