//
//  InferenceOptions.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import LMDServing
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceOptions")

struct InferenceOptions: ParsableArguments {
  @Flag(help: "Suspend up to two requests between generation steps for higher-priority requests.")
  var preemption = false

  @Option(help: "Limit rendered prompt tokens for chat and text generation only.")
  var generationPromptLimit: Int?

  @Option(
    name: .customLong("prompt-cache-disk-mb"),
    help: "Keep up to this many MiB of prompt state per model on disk. Zero disables persistence.")
  var promptCacheDiskMB = 0

  @Option(
    name: .customLong("active-kv-disk-mb"),
    help: "Limit temporary attention storage to this many MiB for one active text request.")
  var activeKVDiskMB: Int?

  @Option(help: "Save recurrent state in disk prompt snapshots as exact or int8.")
  var recurrentSnapshot: RecurrentSnapshot = .exact

  @Option(
    help: "Set active gated delta state precision to fp32 or bf16.",
    transform: { value in
      guard let precision = RecurrentStatePrecision(rawValue: value) else {
        throw ValidationError("Use --state-format fp32 or bf16.")
      }
      return precision
    })
  var stateFormat: RecurrentStatePrecision = .fp32

  @Option(help: "Set reasoning effort when a request omits both effort and enable_thinking.")
  var defaultReasoningEffort: ReasoningEffort?

  @Option(help: "Override each request's reasoning effort and enable_thinking.")
  var reasoningEffort: ReasoningEffort?

  @Option(help: "Use 4-bit or 8-bit affine KV compression when a text request omits kv_bits.")
  var kvBits: Int?

  @Flag(name: .customLong("bf16-kv"), help: "Store attention keys and values in BF16.")
  var bf16KV = false

  @Flag(
    name: .customLong("int8-kv"), help: "Store attention keys and values as symmetric signed INT8.")
  var int8KV = false

  @Flag(name: .customLong("nvfp4-kv"), help: "Store Qwen4 MoE attention keys and values in NVFP4.")
  var nvfp4KV = false

  @Option(
    name: .customLong("turbo-kv-bits"),
    help:
      "Enable TurboQuant at 2, 2.5, 3, 3.5, 4, 6 or 8 bits. Boundary layers use eight-bit affine quantization."
  )
  var turboKVBits: TurboKVPrecision?

  @Option(
    name: .customLong("coreml-prefill"),
    help: "Use a matching .mlmodelc or .swiftlmsplit for cold text chat prompts.")
  var coreMLPrefillPath: String?

  @Option(help: "Score long text prompts with a local dense model.")
  var specPrefillDraft: String?

  @Option(help: "Load one local MLX or PEFT LoRA adapter for the model's lifetime.")
  var adapter: String?

  @Option(help: "Require this SHA-256 revision of the local adapter.")
  var adapterDigest: String?

  @Option(help: "Compile a Core ML prefix model for this many tokens and exit.")
  var exportPrefill: Int?

  var usesDefaultPrefill: Bool {
    coreMLPrefillPath == nil && specPrefillDraft == nil && exportPrefill == nil
  }

  var attentionFormat: AttentionCacheFormat? {
    if bf16KV { return .bf16 }
    if int8KV { return .int8 }
    if nvfp4KV { return .nvfp4 }
    return nil
  }

  func validateReasoning(thinkingBudget: Int?) throws {
    if reasoningEffort != nil, defaultReasoningEffort != nil {
      throw ValidationError("Choose either --reasoning-effort or --default-reasoning-effort.")
    }
    if thinkingBudget != nil, (reasoningEffort ?? defaultReasoningEffort)?.enabled == false {
      throw ValidationError("--thinking-budget requires an effort that enables thinking.")
    }
  }
}
