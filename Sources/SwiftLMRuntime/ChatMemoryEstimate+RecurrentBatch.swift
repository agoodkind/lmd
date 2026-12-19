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
    if vision, let options, options.kvFormat != nil || options.kvBits != nil || options.turboKV {
      try reserveVisionHistory(&costs, model: model, tokens: tokens, options: options)
      return
    }
    if let options, options.turboKV, (options.parallel ?? 1) > 1 {
      // Conversion can retain the native and packed histories at the same time.
      costs.prefill = try sum(costs.prefill, costs.cache)
      costs.decode = try sum(costs.decode, costs.cache)
      return
    }
    guard tokens > 0, !vision, let options,
      (options.parallel ?? 1) > 1 || (options.kvFormat == .bf16 && options.preemption),
      options.speculation == nil || options.supportsBatchedMTP, options.draftModel == nil,
      !options.turboKV, options.kvBits == nil,
      options.kvFormat != .nvfp4,
      options.activeKVDiskMB == nil,
      (options.prefillBackend ?? .mlx) == .mlx
    else { return }
    let recurrent: Int64
    if model.usesQwenGatedDelta {
      recurrent = try model.recurrentLayers()
      guard recurrent > 0 || options.supportsBatchedMTP || options.streamExperts,
        recurrent < model.numHiddenLayers
      else {
        return
      }
    } else {
      guard ["qwen2", "qwen3"].contains(model.modelType), options.kvFormat != nil,
        (options.parallel ?? 1) > 1
      else { return }
      recurrent = 0
    }
    // BatchLayer pads each attention row before concatenation. RecurrentBatchLayer
    // keeps the packed input and updated output state until it saves the rows.
    // Both copies use the selected storage precision. The workspace includes the FP32 cast.
    var packing = try product(Limits.pair, costs.cache)
    if options.supportsBatchedMTP {
      let layout = try model.cacheLayout(bytes: model.elementBytes())
      packing = try sum(packing, layout.fixed)
    }
    if options.kvFormat != nil {
      // The batch expands packed rows before attention.
      let densePair = try product(Limits.pair, model.heads, model.dimension, Limits.floatBytes)
      let expanded = try product(tokens, model.numHiddenLayers - recurrent, densePair)
      packing = try sum(packing, expanded)
    }
    costs.prefill = try sum(costs.prefill, packing)
    costs.decode = try sum(costs.decode, packing)
    log.debug("memory.recurrent_batch_reserved bytes=\(packing, privacy: .public)")
  }

  private static func reserveVisionHistory(
    _ costs: inout Costs, model: Model, tokens: Int64, options: ChatLoadOptions
  ) throws {
    let width = try product(model.heads, model.dimension, Limits.pair)
    let native = try product(tokens, width, model.numHiddenLayers, Limits.floatBytes)
    // Visual prefill can retain native history until conversion completes.
    costs.prefill = try sum(costs.prefill, native)
    if options.kvFormat != nil {
      let packed = try product(Limits.pair, costs.cache)
      costs.decode = try sum(costs.decode, packed, native)
      costs.prefill = try sum(costs.prefill, packed)
    } else if options.turboKV {
      costs.decode = try sum(costs.decode, native)
    }
  }
}
