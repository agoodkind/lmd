//
//  PendingSpawns.swift
//  LMDServeSupport
//
//  The listener claims the exact server that started the child. Another load
//  can use the same model ID before the first child sends its greeting.
//

import Synchronization

public final class PendingSpawns<Server: Sendable>: Sendable {
  private let byToken = Mutex<[String: Server]>([:])

  public init() {}

  public func register(token: String, server: Server) {
    byToken.withLock { $0[token] = server }
  }

  /// Consume the greeting before the next XPC frame can report readiness.
  public func claim(token: String) -> Server? {
    byToken.withLock { $0.removeValue(forKey: token) }
  }

  public func drop(token: String) {
    _ = claim(token: token)
  }
}
