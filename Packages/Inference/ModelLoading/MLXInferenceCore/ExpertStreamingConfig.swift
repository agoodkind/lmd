//
//  ExpertStreamingConfig.swift
//  MLXInferenceCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "ExpertStreamingConfig")

/// SwiftLM's layer split reads this flag. LMD streams experts inside each model
/// and does not turn on streaming for the whole process.
public struct ExpertStreamingConfig: Sendable {
  public static let shared = Self()

  public let isEnabled = false
}
