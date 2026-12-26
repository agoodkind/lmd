//
//  MLXServer+Health.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import LMDServing
import MLX
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "MLXServerHealth")

extension MLXServer {
  func registerHealth(
    on router: Router<ConnectionRequestContext>,
    config: ServerConfig,
    stats: ServerStats,
    partitionPlan: PartitionPlan?,
    generation: GenerationStatus?
  ) throws {
    let capabilities = generation?.capabilities
    let reasoning = try JSONDecoder().decode(
      JSONValue.self, from: JSONEncoder().encode(capabilities))
    registerAllocatorRoute(router, loadPeakBytes: Memory.peakMemory, reasoning: capabilities)
    let partition = partitionPlan.map { config.healthPartition($0) }
    router.get("/health") { _, _ -> Response in
      let health = await Health(
        config: config,
        reasoning: reasoning,
        prefill: generation?.coreMLPrefill?.status,
        snapshot: stats.snapshot(),
        peakBatchSize: generation?.peakBatchSize ?? 0,
        partition: partition)
      return try healthResponse(health)
    }
    router.get("/v1/models") { _, _ -> Response in
      let model = JSONValue.object([
        "id": .string(config.modelId),
        "object": .string("model"),
        "created": .int(Int(Date().timeIntervalSince1970)),
        "owned_by": .string("mlx-community"),
        "reasoning": reasoning,
      ])
      let list = JSONValue.object(["object": .string("list"), "data": .array([model])])
      return try healthResponse(list)
    }
  }
}

private func healthResponse(_ value: some Encodable) throws -> Response {
  let encoder = JSONEncoder()
  encoder.keyEncodingStrategy = .convertToSnakeCase
  let data = try encoder.encode(value)
  return Response(
    status: .ok, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: data)))
}

// MARK: - Health

private struct Health: Encodable {
  let config: ServerConfig
  let reasoning: JSONValue
  let prefill: CoreMLPrefill.Status?
  let snapshot: ServerStats.Snapshot
  let peakBatchSize: Int
  let partition: [String: JSONValue]?

  private enum Keys: String, CodingKey {
    case status, model, reasoning, defaultReasoningEffort, reasoningEffort, vision
    case memory, coremlPrefill, stats, partition, experts
  }

  func encode(to encoder: Encoder) throws {
    var fields = encoder.container(keyedBy: Keys.self)
    try fields.encode("ok", forKey: .status)
    try fields.encode(config.modelId, forKey: .model)
    try fields.encode(reasoning, forKey: .reasoning)
    try fields.encode(config.defaultReasoningEffort?.rawValue, forKey: .defaultReasoningEffort)
    try fields.encode(config.reasoningEffort?.rawValue, forKey: .reasoningEffort)
    try fields.encode(config.isVision, forKey: .vision)
    try fields.encode(memory, forKey: .memory)
    try fields.encode(statistics, forKey: .stats)
    if let prefill {
      try fields.encode(prefill, forKey: .coremlPrefill)
    } else {
      try fields.encode(["enabled": false], forKey: .coremlPrefill)
    }
    try fields.encodeIfPresent(partition, forKey: .partition)
    try fields.encodeIfPresent(config.experts?.metrics(), forKey: .experts)
  }

  private var memory: [String: JSONValue] {
    let reading = Memory.snapshot()
    let device = GPU.deviceInfo()
    let unit = Int(MLXServer.bytesPerMiB)
    return [
      "active_mb": .int(reading.activeMemory / unit),
      "peak_mb": .int(reading.peakMemory / unit),
      "cache_mb": .int(reading.cacheMemory / unit),
      "limit_mb": .int(Memory.memoryLimit / unit),
      "total_system_mb": .int(device.memorySize / unit),
      "gpu_architecture": .string(device.architecture),
    ]
  }

  private var statistics: [String: JSONValue] {
    let hundredths = 100.0
    return [
      "peak_batch_size": .int(peakBatchSize),
      "requests_total": .int(snapshot.requestsTotal),
      "requests_active": .int(snapshot.requestsActive),
      "tokens_generated": .int(snapshot.tokensGenerated),
      "avg_tokens_per_sec": .double((snapshot.avgTokensPerSec * hundredths).rounded() / hundredths),
    ]
  }
}
