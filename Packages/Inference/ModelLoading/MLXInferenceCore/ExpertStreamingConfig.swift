//
//  ExpertStreamingConfig.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import os

private let log = AppLogger.logger(category: "ExpertStreamingConfig")

public final class ExpertStreamingConfig: Sendable {
  public static let shared = ExpertStreamingConfig()

  private let enabled: OSAllocatedUnfairLock<Bool>

  private init() {
    enabled = OSAllocatedUnfairLock(initialState: false)
  }

  public var isEnabled: Bool { enabled.withLock { $0 } }

  func activate(modelDirectory _: URL, useDirectIO _: Bool) {
    enabled.withLock { $0 = true }
    log.info("expert_streaming.activated")
  }

  func deactivate() {
    enabled.withLock { $0 = false }
    log.info("expert_streaming.deactivated")
  }
}
