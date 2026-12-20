//
//  InferenceAdmission.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceAdmission")

struct InferenceAdmission: Codable, Equatable, Sendable {
  enum Limit: String, Codable, Sendable {
    case checkpointPath = "checkpoint_path"
    case memoryPressure = "memory_pressure"
    case reserve
  }

  let checkpoint: String
  let path: String
  let pathExists: Bool
  let estimateBytes: Int64?
  let availableBytes: Int64
  let pressureLevel: UInt32
  let reserveBytes: Int64
  let blockingLimit: Limit?

  enum CodingKeys: String, CodingKey {
    case checkpoint, path
    case pathExists = "path_exists"
    case estimateBytes = "estimate_bytes"
    case availableBytes = "available_bytes"
    case pressureLevel = "pressure_level"
    case reserveBytes = "reserve_bytes"
    case blockingLimit = "blocking_limit"
  }

  struct MemoryReading: Equatable, Sendable {
    let availableBytes: Int64
    let pressureLevel: UInt32
  }

  var admitted: Bool { blockingLimit == nil }

  static func decide(
    checkpoint: InferenceCheckpoint,
    pathExists: Bool,
    estimateBytes: Int64?,
    memory: MemoryReading,
    reserveBytes: Int64
  ) -> InferenceAdmission {
    let limit: Limit?
    if !pathExists {
      limit = .checkpointPath
    } else if memory.pressureLevel != InferenceProcess.normalPressure {
      limit = .memoryPressure
    } else if let estimateBytes, memory.availableBytes - estimateBytes < reserveBytes {
      limit = .reserve
    } else {
      limit = nil
    }
    return InferenceAdmission(
      checkpoint: checkpoint.repo,
      path: checkpoint.localPath,
      pathExists: pathExists,
      estimateBytes: estimateBytes,
      availableBytes: memory.availableBytes,
      pressureLevel: memory.pressureLevel,
      reserveBytes: reserveBytes,
      blockingLimit: limit)
  }

  func save(to file: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(self).write(to: file, options: .atomic)
    log.notice(
      "admission.recorded checkpoint=\(checkpoint, privacy: .public) admitted=\(admitted, privacy: .public)"
    )
  }
}
