//
//  PromptCacheSearch.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// A single lookup can find a longer prefix than the state it can restore.
public struct PromptCacheSearch {
  private var prefix: Int
  private var lastLost: Int
  private var failedRead: Int

  public init() {
    prefix = 0
    lastLost = 0
    failedRead = 0
  }

  public mutating func match(_ length: Int, lost: [Int]) {
    prefix = max(prefix, length)
    if let position = lost.last(where: { $0 <= length }) {
      lastLost = max(lastLost, position)
    }
  }

  public mutating func failed(_ count: Int) {
    failedRead = max(failedRead, count)
  }

  public func result(restored: Int, fromDisk: Bool, replay: Bool = false) -> PromptReuse {
    let end: PromptReuse.End
    let count: Int
    if failedRead > restored {
      end = .diskReadFailed
      count = failedRead
    } else if prefix > restored {
      end = .withoutState
      count = prefix - restored
    } else {
      end = prefix > 0 ? .prefixEnd : .nothingMatched
      count = prefix
    }
    // Replaying the final token computes logits even when the full prefix matched.
    let reused = replay && restored > 0 ? restored - 1 : restored
    return PromptReuse(
      cachedTokens: reused,
      prefixTokens: prefix,
      stateSource: reused == 0 ? nil : (fromDisk ? .disk : .memory),
      lostState: lastLost > restored || failedRead > restored,
      reuseEnd: end,
      reuseEndTokens: count)
  }
}

// MARK: - PromptReuse

public struct PromptReuse: Encodable, Equatable, Sendable {
  public enum Source: String, Encodable, Sendable {
    case memory, disk
  }

  enum End: String, Encodable, Sendable {
    case nothingMatched = "nothing_matched"
    case prefixEnd = "prefix_end"
    case withoutState = "kv_without_state"
    case diskReadFailed = "disk_read_failed"
  }

  public static let miss = PromptCacheSearch().result(restored: 0, fromDisk: false)

  public let cachedTokens: Int
  let prefixTokens: Int
  public let stateSource: Source?
  let lostState: Bool
  let reuseEnd: End
  let reuseEndTokens: Int

  enum CodingKeys: String, CodingKey {
    case cachedTokens = "cached_tokens"
    case prefixTokens = "prefix_tokens"
    case stateSource = "state_source"
    case lostState = "lost_state"
    case reuseEnd = "reuse_end"
    case reuseEndTokens = "reuse_end_tokens"
  }

  public func encode(to encoder: Encoder) throws {
    var fields = encoder.container(keyedBy: CodingKeys.self)
    try fields.encode(cachedTokens, forKey: .cachedTokens)
    try fields.encode(prefixTokens, forKey: .prefixTokens)
    try fields.encode(stateSource, forKey: .stateSource)
    try fields.encode(lostState, forKey: .lostState)
    try fields.encode(reuseEnd, forKey: .reuseEnd)
    try fields.encode(reuseEndTokens, forKey: .reuseEndTokens)
  }
}
