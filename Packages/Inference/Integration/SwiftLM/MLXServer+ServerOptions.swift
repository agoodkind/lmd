//
//  MLXServer+ServerOptions.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDModels
import LMDServing
import MLXInferenceCore

private let log = AppLogger.logger(category: "MLXServerServerOptions")

extension MLXServer: ServerOptions {
  var hasAttentionFormat: Bool { attentionFormat != nil }
  var hasTurboPrecision: Bool { turboKVBits != nil }
  var usesFP32State: Bool { stateFormat == .fp32 }
  var usesBF16State: Bool { stateFormat == .bf16 }
  var usesExactSnapshots: Bool { recurrentSnapshot == .exact }
  var usesInt8Snapshots: Bool { recurrentSnapshot == .int8 }

  func isLocalDirectory(_ path: String) -> Bool { ModelStorage.isLocalDirectoryPath(path) }
  func invalidOption(_ message: String) -> any Error { ValidationError(message) }
}
