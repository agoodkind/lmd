//
//  ClusterReplies.swift
//  SwiftLMControl
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ClusterReplies")

// A cluster call needs both the broker's acknowledgment and its separate result.
// XPC can deliver either callback first.
final class ClusterReplies: @unchecked Sendable {
  typealias Acknowledgment = @Sendable (Result<BrokerResponse, Error>) -> Void

  private struct Pending {
    let continuation: CheckedContinuation<Data, Error>
    var accepted = false
    var result: Result<Data, Error>?
  }

  // Serialize sends with close. A send can also invoke its callback synchronously.
  private let lock = NSRecursiveLock()
  private var closed = false
  private var pending: [UUID: Pending] = [:]

  private var unavailable: BrokerClientError {
    .sessionUnavailable(message: "The broker disconnected.")
  }

  func sendWhenOpen(_ operation: () throws -> Void) throws {
    try lock.withLock {
      guard !closed else { throw unavailable }
      try operation()
    }
  }

  func request(
    _ id: UUID,
    send: (_ acknowledge: @escaping Acknowledgment) throws -> Void,
    cancel: @Sendable () throws -> Void
  ) async throws -> Data {
    let data: Data = try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        do {
          try sendWhenOpen {
            try Task.checkCancellation()
            guard pending[id] == nil else {
              throw BrokerClientError.streamFailed(message: "Duplicate cluster request ID.")
            }
            pending[id] = Pending(continuation: continuation)
            log.debug("cluster.awaiting id=\(id.uuidString, privacy: .public)")
            do {
              try send { [weak self] result in self?.acknowledge(id, result) }
            } catch {
              log.error("cluster.send_failed id=\(id.uuidString, privacy: .public)")
              pending.removeValue(forKey: id)?.continuation.resume(throwing: error)
            }
          }
        } catch {
          log.error("cluster.registration_failed id=\(id.uuidString, privacy: .public)")
          continuation.resume(throwing: error)
        }
      }
    } onCancel: {
      self.cancelRequest(id, send: cancel)
    }
    try Task.checkCancellation()
    return data
  }

  private func cancelRequest(_ id: UUID, send: () throws -> Void) {
    lock.withLock {
      guard let call = pending.removeValue(forKey: id) else { return }
      call.continuation.resume(throwing: CancellationError())
      do {
        try send()
      } catch {
        log.error("cluster.cancel_failed id=\(id.uuidString, privacy: .public)")
      }
    }
  }

  private func acknowledge(_ id: UUID, _ reply: Result<BrokerResponse, Error>) {
    lock.withLock {
      guard pending[id]?.accepted == false else { return }
      switch reply {
      case .success(.ok):
        pending[id]?.accepted = true
        finishIfReady(id)
      case .success(.error(let error)):
        pending.removeValue(forKey: id)?.continuation.resume(throwing: error)
      case .failure(let error):
        pending.removeValue(forKey: id)?.continuation.resume(throwing: error)
      default:
        let error = BrokerClientError.unexpectedResponse(message: "Unexpected cluster reply.")
        pending.removeValue(forKey: id)?.continuation.resume(throwing: error)
      }
    }
  }

  func deliver(_ reply: BrokerResponse) {
    switch reply {
    case let .clusterJSON(id, data):
      receive(id, .success(data))
    case let .clusterError(id, error):
      receive(id, .failure(error))
    default:
      break
    }
  }

  private func receive(_ id: UUID, _ result: Result<Data, Error>) {
    lock.withLock {
      guard pending[id]?.result == nil else { return }
      pending[id]?.result = result
      finishIfReady(id)
    }
  }

  private func finishIfReady(_ id: UUID) {
    guard pending[id]?.accepted == true, let result = pending[id]?.result else { return }
    pending.removeValue(forKey: id)?.continuation.resume(with: result)
  }

  @discardableResult
  func disconnected() -> Bool {
    lock.withLock {
      guard !closed else { return false }
      closed = true
      let requests = pending
      pending.removeAll()
      for request in requests.values { request.continuation.resume(throwing: unavailable) }
      return true
    }
  }
}
