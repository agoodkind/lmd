//
//  ReasoningEffort.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "ReasoningEffort")

public enum ReasoningEffort: String, Codable, Sendable {
  case disabled = "none"
  case high
  case low
  case max
  case medium
  case minimal
  case off
  case on
  case xhigh

  public var enabled: Bool {
    log.debug("reasoning.effort_selected effort=\(self.rawValue, privacy: .public)")
    return self != .disabled && self != .off
  }
}
