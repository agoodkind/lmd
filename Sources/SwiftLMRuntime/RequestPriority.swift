//
//  RequestPriority.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "RequestPriority")

public enum RequestPriority: String, Sendable, Codable {
  case background
  case foreground
  case normal

  @TaskLocal public static var current: RequestPriority = .normal

  private static let promotionSeconds: Int64 = 10
  private static let foregroundRank: Int64 = 2

  private var baseRank: Int64 {
    switch self {
    case .foreground: return Self.foregroundRank
    case .normal: return 1
    case .background: return 0
    }
  }

  func effective(since: ContinuousClock.Instant?, now: ContinuousClock.Instant) -> Self {
    guard let since, since.duration(to: now) >= .seconds(Self.promotionSeconds) else { return self }
    return .foreground
  }

  static func nextIndex(
    _ waiting: [(priority: RequestPriority, since: ContinuousClock.Instant)],
    now: ContinuousClock.Instant
  ) -> Int? {
    var selected: Int?
    var best: Int64 = -1
    for (index, waiter) in waiting.enumerated() {
      let rank = waiter.priority.effective(since: waiter.since, now: now).baseRank
      // Keep the first waiter when several requests share the same effective priority.
      if rank > best {
        selected = index
        best = rank
      }
    }
    if let selected {
      log.debug("request.selected index=\(selected, privacy: .public)")
    }
    return selected
  }
}
