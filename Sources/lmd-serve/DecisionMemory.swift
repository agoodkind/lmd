//
//  DecisionMemory.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "DecisionMemory")
private let signposter = AppLogger.signposter(category: "Performance")

func decisionMemory(_ model: ModelDescriptor, config: ModelLoadConfig) throws -> ChatMemoryEstimate?
{
  let directory = URL(fileURLWithPath: model.path, isDirectory: true)
  let decision = directory.appendingPathComponent("decision_config.json")
  guard FileManager.default.fileExists(atPath: decision.path) else { return nil }
  let interval = signposter.beginInterval("decision.estimate")
  defer { signposter.endInterval("decision.estimate", interval) }
  do {
    let estimate = try ChatMemoryEstimate.estimateDecision(
      metadata: Data(contentsOf: directory.appendingPathComponent("config.json")),
      decision: Data(contentsOf: decision),
      modelBytes: model.sizeBytes,
      contextLength: config.contextLength,
      options: config.chat)
    guard let estimate else { return nil }
    let head = directory.appendingPathComponent("readout.safetensors")
    guard FileManager.default.isReadableFile(atPath: head.path) else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Install readout.safetensors beside the model.")
    }
    return estimate
  } catch {
    log.error("decision.estimate_failed model=\(model.id, privacy: .public)")
    throw BrokerError(kind: .invalidRequest, message: "Check the Decision 3.0 checkpoint. \(error)")
  }
}
