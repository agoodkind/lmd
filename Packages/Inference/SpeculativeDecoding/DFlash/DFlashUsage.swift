//
//  DFlashUsage.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "DFlashUsage")

public struct DFlashUsage: Codable, Equatable, Sendable {
  public let proposedTokens: Int
  public let acceptedTokens: Int
  public let verifyCycles: Int
  public let draftMs: Double
  public let replayMs: Double
  public let verifyMs: Double
  public let elapsedMs: Double
  public internal(set) var candidateNodes: Int?

  package func through(generated: Int) -> Self {
    // Each verification cycle needs one target token before its accepted drafts.
    // The batcher can also emit the next target token at the end of the cycle.
    let accepted = min(acceptedTokens, max(0, generated - verifyCycles))
    return Self(
      proposedTokens: proposedTokens,
      acceptedTokens: accepted,
      verifyCycles: verifyCycles,
      draftMs: draftMs,
      replayMs: replayMs,
      verifyMs: verifyMs,
      elapsedMs: elapsedMs,
      candidateNodes: candidateNodes)
  }

  enum CodingKeys: String, CodingKey {
    case proposedTokens = "proposed_tokens"
    case acceptedTokens = "accepted_tokens"
    case verifyCycles = "verify_cycles"
    case candidateNodes = "candidate_nodes"
    case draftMs = "draft_ms"
    case replayMs = "replay_ms"
    case verifyMs = "verify_ms"
    case elapsedMs = "elapsed_ms"
  }
}
