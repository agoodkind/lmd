//
//  ChatMemoryEstimate+RecurrentBatch.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import SwiftLMCore

private let log = AppLogger.logger(category: "RecurrentBatchMemory")

extension ChatMemoryEstimate {
  static func reserveRecurrentBatch(
    _ costs: inout Costs, model: Model, tokens: Int64, vision: Bool, options: ChatLoadOptions?
  ) throws {
    guard model.usesQwenGatedDelta, tokens > 0, !vision, let options,
      (options.parallel ?? 1) > 1 || (options.kvFormat == .bf16 && options.preemption),
      options.speculation == nil, options.draftModel == nil,
      !options.streamExperts, !options.turboKV, options.kvBits == nil,
      options.kvFormat == nil || options.kvFormat == .bf16,
      options.activeKVDiskMB == nil,
      (options.prefillBackend ?? .mlx) == .mlx
    else { return }
    let recurrent = try model.recurrentLayers()
    guard recurrent > 0, recurrent < model.numHiddenLayers else { return }
    // BatchLayer pads each attention row before concatenation. RecurrentBatchLayer
    // keeps the packed input and updated output state until it saves the rows.
    // Both copies use the selected storage precision. The workspace includes the FP32 cast.
    var packing = try product(Limits.pair, costs.cache)
    if options.kvFormat == .bf16 {
      // Rows stay in BF16 while the batch pads and joins them. Reserve one
      // additional FP32 copy for the conversion to the query precision.
      let densePair = try product(Limits.pair, model.heads, model.dimension, Limits.floatBytes)
      let expanded = try product(tokens, model.numHiddenLayers - recurrent, densePair)
      packing = try sum(packing, expanded)
    }
    costs.prefill = try sum(costs.prefill, packing)
    costs.decode = try sum(costs.decode, packing)
    log.debug("memory.recurrent_batch_reserved bytes=\(packing, privacy: .public)")
  }
}
