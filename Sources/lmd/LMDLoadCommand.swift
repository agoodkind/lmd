//
//  LMDLoadCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-10.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import Foundation
import SwiftLMControl
import SwiftLMCore

// MARK: - LMDLoadCommand

struct LMDLoadCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "load",
    abstract: "Preload a model into the broker."
  )

  @Argument(help: "Model identifier to preload.")
  var model: String

  @Option(name: .long, help: "Optional stable identifier to assign to the loaded instance.")
  var identifier: String?

  @Option(name: .long, help: "Optional context length for the loaded model.")
  var contextLength: Int?

  @Option(name: .long, help: "Optional TTL in seconds for idle unload.")
  var ttl: Int?

  @Option(
    name: .long,
    help: "Optional eviction priority. Higher wins; chat/video default to 100, embedding to 10."
  )
  var priority: Int?

  @Flag(name: .long, help: "Pin the model so it is never auto-unloaded, evicted, or preempted.")
  var pinned = false

  @Flag(name: .long, help: "Return only an estimate without loading the model.")
  var estimateOnly = false

  @Flag(name: .long, help: "Include the effective load config in the response.")
  var echoLoadConfig = false

  @OptionGroup(title: "Persistent cluster")
  var clusterOptions: ClusterLoadArguments

  @Flag(name: .customLong("dflash"), help: "Use the sole compatible local Qwen3.5 DFlash draft.")
  var dflash = false

  @Flag(
    name: .customLong("dflash2"), help: "Use a local DFlash2 draft for Qwen3.8 27B or Qwen4.")
  var dflash2 = false

  @Flag(name: .long, help: "Use a prediction head or the assistant selected by --draft-model.")
  var mtp = false

  @Flag(help: "Read selected experts from Qwen4 MoE safetensors or Qwen4 and Qwen3.5 MoE GGUF.")
  var streamExperts = false

  @Option(
    name: .customLong("kv-bits"),
    help: "Use 4 or 8 bits for affine attention caches.",
    transform: LMDLoadCommand.parseAffineBits)
  var kvBits: ChatLoadOptions.AffineBits?

  @Option(
    name: .customLong("kv-format"),
    help: "Store attention keys and values as bf16, int8 or Qwen4 MoE nvfp4.",
    transform: LMDLoadCommand.parseKVFormat)
  var kvFormat: ChatLoadOptions.KVFormat?

  @Option(
    help: "Store live recurrent state as fp32 or bf16.",
    transform: LMDLoadCommand.parseStateFormat)
  var stateFormat: ChatLoadOptions.StateFormat?

  @Option(
    help: "Save recurrent state on disk as exact or int8.",
    transform: LMDLoadCommand.parseSnapshot)
  var recurrentSnapshot: ChatLoadOptions.RecurrentSnapshot?

  @Flag(name: .customLong("turbo-kv"), help: "Compress eligible text caches with TurboQuant.")
  var turboKV = false

  @Option(
    name: .customLong("turbo-kv-bits"),
    help: "Set TurboQuant precision to 2, 2.5, 3, 3.5, 4, 6 or 8 bits.",
    transform: LMDLoadCommand.parseTurboPrecision)
  var turboPrecision: ChatLoadOptions.TurboPrecision?

  @Option(
    name: .customLong("active-kv-disk-mb"),
    help: "Store older attention keys and values on disk during a request. Set a limit in MiB.")
  var activeKVDiskMB: Int?

  @Option(
    name: .customLong("prompt-cache-disk-mb"),
    help: "Disk cache per model in MiB. Zero disables it.")
  var promptCacheDiskMB: Int?

  @Option(help: "Local ID of a standard or DFlash draft, DFlash2 override or MTP assistant.")
  var draftModel: String?

  @Option(help: "Number of prompt prefixes to retain in memory.")
  var promptCacheEntries: Int?

  @Flag(name: .long, help: "Load the language model without the vision encoder.")
  var languageOnly = false

  @Option(help: "Load a local MLX or PEFT LoRA directory or a Qwen2 GGUF LoRA file.")
  var adapter: String?

  @Flag(name: .customLong("coreml-prefill"), help: "Use the model's prefill.mlmodelc bundle.")
  var coreMLPrefill = false

  @Flag(name: .customLong("coreml-split-prefill"), help: "Use the split Core ML prefill bundle.")
  var coreMLSplitPrefill = false

  @Flag(name: .customLong("spec-prefill"), help: "Use --draft-model to select long prompt chunks.")
  var specPrefill = false

  private var prefillBackend: ChatLoadOptions.PrefillBackend? {
    if specPrefill { return .specPrefill }
    if coreMLSplitPrefill { return .coreMLSplit }
    return coreMLPrefill ? .coreML : nil
  }

  @Option(help: "Prompt tokens to process per prefill step.")
  var prefillSize: Int?

  @Option(help: "Concurrent SwiftLM request slots.")
  var parallel: Int?

  @Flag(help: "Let higher-priority requests interrupt generation.")
  var preemption = false

  @Option(name: .customLong("memory-limit-mb"), help: "MLX memory reclamation threshold in MiB.")
  var memoryLimitMB: Int?

  @Option(
    name: .long,
    help: "Use this reasoning effort when a request omits its reasoning settings.",
    transform: LMDLoadCommand.parseEffort)
  var defaultReasoningEffort: ReasoningEffort?

  @Option(
    name: .long,
    help: "Force this reasoning effort for every request to the loaded model.",
    transform: LMDLoadCommand.parseEffort)
  var reasoningEffort: ReasoningEffort?

  private static func parseAffineBits(_ value: String) throws -> ChatLoadOptions.AffineBits {
    guard let bits = Int(value), let precision = ChatLoadOptions.AffineBits(rawValue: bits) else {
      throw ValidationError("Choose 4 or 8 for --kv-bits.")
    }
    return precision
  }

  private static func parseKVFormat(_ value: String) throws -> ChatLoadOptions.KVFormat {
    guard let format = ChatLoadOptions.KVFormat(rawValue: value) else {
      throw ValidationError("Use --kv-format bf16, int8 or nvfp4.")
    }
    return format
  }

  private static func parseStateFormat(_ value: String) throws -> ChatLoadOptions.StateFormat {
    guard let precision = ChatLoadOptions.StateFormat(rawValue: value) else {
      throw ValidationError("Choose fp32 or bf16 for --state-format.")
    }
    return precision
  }

  private static func parseSnapshot(_ value: String) throws -> ChatLoadOptions.RecurrentSnapshot {
    guard let format = ChatLoadOptions.RecurrentSnapshot(rawValue: value) else {
      throw ValidationError("Choose exact or int8 for --recurrent-snapshot.")
    }
    return format
  }

  private static func parseTurboPrecision(_ value: String) throws -> ChatLoadOptions.TurboPrecision
  {
    guard let bits = Double(value), let precision = ChatLoadOptions.TurboPrecision(rawValue: bits)
    else { throw ValidationError("Choose 2, 2.5, 3, 3.5, 4, 6 or 8 bits for TurboQuant.") }
    return precision
  }

  private static func parseEffort(_ value: String) throws -> ReasoningEffort {
    guard let effort = ReasoningEffort(rawValue: value) else {
      throw ValidationError(
        "Choose none, off, on, minimal, low, medium, high, xhigh or max for reasoning effort.")
    }
    return effort
  }

  func validate() throws {
    if [specPrefill, coreMLPrefill, coreMLSplitPrefill].count(where: { $0 }) > 1 {
      throw ValidationError("Choose one prefill backend.")
    }
    if specPrefill, draftModel == nil {
      throw ValidationError("Select a local scoring model with --draft-model.")
    }
    if [mtp, dflash, dflash2].count(where: { $0 }) > 1 {
      throw ValidationError("Select one of --mtp, --dflash or --dflash2.")
    }
    guard defaultReasoningEffort == nil || reasoningEffort == nil else {
      throw ValidationError("Choose either --default-reasoning-effort or --reasoning-effort.")
    }
  }

  mutating func run() throws {
    var speculation: ChatLoadOptions.Speculation?
    if dflash { speculation = .dflash }
    if dflash2 { speculation = .dflash2 }
    if mtp { speculation = .mtp }
    let options = ChatLoadOptions(
      prefillBackend: prefillBackend,
      languageOnly: languageOnly,
      adapter: adapter.map { URL(fileURLWithPath: $0).standardizedFileURL.path },
      draftModel: draftModel,
      speculation: speculation,
      streamExperts: streamExperts,
      turboKV: turboKV,
      turboKVBits: turboPrecision,
      kvBits: kvBits,
      kvFormat: kvFormat,
      stateFormat: stateFormat,
      recurrentSnapshot: recurrentSnapshot,
      activeKVDiskMB: activeKVDiskMB,
      promptCacheDiskMB: promptCacheDiskMB,
      promptCacheEntries: promptCacheEntries,
      prefillSize: prefillSize,
      parallel: parallel,
      preemption: preemption,
      memoryLimitMB: memoryLimitMB,
      defaultReasoningEffort: defaultReasoningEffort,
      reasoningEffort: reasoningEffort,
      cluster: try clusterOptions.options()
    )
    do {
      try options.validateCluster()
    } catch {
      throw ValidationError(error.localizedDescription)
    }
    try loadCommand(
      request: ModelLoadRequest(
        model: model,
        identifier: identifier,
        contextLength: contextLength,
        ttlSeconds: ttl,
        priority: priority,
        pinned: pinned,
        estimateOnly: estimateOnly,
        echoLoadConfig: echoLoadConfig,
        chat: options == ChatLoadOptions() ? nil : options
      )
    )
  }
}
