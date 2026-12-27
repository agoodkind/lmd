//
//  SwiftLMCore.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation

/// Marker type + version identifier for the SwiftLMCore module.
///
/// Shared types, errors, and logging helpers used by every other SwiftLM
/// library live here. The module does not perform IO.
public enum SwiftLMCore {
  public static let version = "0.1.0"
}

// MARK: - ChatLoadOptions

/// The broker resolves a local draft identifier to its directory before launching SwiftLM.
public struct ChatLoadOptions: Codable, Equatable, Sendable {
  public enum Speculation: String, Codable, Sendable {
    case dflash
    case dflash2
    case mtp
    case standard
  }

  public enum PrefillBackend: String, Codable, Sendable {
    case coreML = "coreml"
    case coreMLSplit = "coreml_split"
    case specPrefill = "specprefill"
    case mlx
  }

  public enum AffineBits: Int, Codable, Sendable {
    case four = 4
    case eight = 8
  }

  public enum KVFormat: String, Codable, Sendable {
    case bf16
    case int8
    case nvfp4
  }

  public enum StateFormat: String, Codable, Sendable {
    case bf16
    case fp32
  }

  public enum RecurrentSnapshot: String, Codable, Sendable {
    case exact
    case int8
  }

  public enum TurboPrecision: Double, Codable, Sendable {
    case two = 2
    case twoAndHalf = 2.5
    case three = 3
    case threeAndHalf = 3.5
    case four = 4
    case six = 6
    case eight = 8

    public var argument: String {
      let whole = Int(rawValue)
      return Double(whole) == rawValue ? String(whole) : String(rawValue)
    }
  }

  private enum ModelTarget: String, Codable, Sendable {
    case text
    case vision
  }

  public let prefillBackend: PrefillBackend?
  public let languageOnly: Bool
  private var mtpTarget: ModelTarget?
  private var dflashTarget: ModelTarget?
  private var expertTarget: ModelTarget?
  public var adapter: String?
  public var adapterDigest: String?
  public var draftModel: String?
  public let speculation: Speculation?
  public let streamExperts: Bool
  public let turboKV: Bool
  public let turboKVBits: TurboPrecision?
  public let kvBits: AffineBits?
  public let kvFormat: KVFormat?
  public let stateFormat: StateFormat?
  public let recurrentSnapshot: RecurrentSnapshot?
  public let activeKVDiskMB: Int?
  public let promptCacheDiskMB: Int?
  public let promptCacheEntries: Int?
  public let prefillSize: Int?
  public let parallel: Int?
  public let preemption: Bool
  public let memoryLimitMB: Int?
  public let defaultReasoningEffort: ReasoningEffort?
  public let reasoningEffort: ReasoningEffort?

  public init(
    prefillBackend: PrefillBackend? = nil,
    languageOnly: Bool = false,
    adapter: String? = nil,
    draftModel: String? = nil,
    speculation: Speculation? = nil,
    streamExperts: Bool = false,
    turboKV: Bool = false,
    turboKVBits: TurboPrecision? = nil,
    kvBits: AffineBits? = nil,
    kvFormat: KVFormat? = nil,
    stateFormat: StateFormat? = nil,
    recurrentSnapshot: RecurrentSnapshot? = nil,
    activeKVDiskMB: Int? = nil,
    promptCacheDiskMB: Int? = nil,
    promptCacheEntries: Int? = nil,
    prefillSize: Int? = nil,
    parallel: Int? = nil,
    preemption: Bool = false,
    memoryLimitMB: Int? = nil,
    defaultReasoningEffort: ReasoningEffort? = nil,
    reasoningEffort: ReasoningEffort? = nil
  ) {
    self.prefillBackend = prefillBackend
    self.languageOnly = languageOnly
    self.adapter = adapter
    self.draftModel = draftModel
    self.speculation = speculation
    self.streamExperts = streamExperts
    self.turboKV = turboKV || turboKVBits != nil
    self.turboKVBits = turboKVBits
    self.kvBits = kvBits
    self.kvFormat = kvFormat
    self.stateFormat = stateFormat
    self.recurrentSnapshot = recurrentSnapshot
    self.activeKVDiskMB = activeKVDiskMB
    self.promptCacheDiskMB = promptCacheDiskMB
    self.promptCacheEntries = promptCacheEntries
    self.prefillSize = prefillSize
    self.parallel = parallel
    self.preemption = preemption
    self.memoryLimitMB = memoryLimitMB
    self.defaultReasoningEffort = defaultReasoningEffort
    self.reasoningEffort = reasoningEffort
  }

  enum CodingKeys: String, CodingKey {
    case prefillBackend = "prefill_backend"
    case languageOnly = "language_only"
    case mtpTarget = "mtp_target"
    case dflashTarget = "dflash_target"
    case expertTarget = "expert_target"
    case adapter
    case adapterDigest = "adapter_digest"
    case draftModel = "draft_model"
    case speculation
    case streamExperts = "stream_experts"
    case turboKV = "turbo_kv"
    case turboKVBits = "turbo_kv_bits"
    case kvBits = "kv_bits"
    case kvFormat = "kv_format"
    case stateFormat = "state_format"
    case recurrentSnapshot = "recurrent_snapshot"
    case activeKVDiskMB = "active_kv_disk_mb"
    case promptCacheDiskMB = "prompt_cache_disk_mb"
    case promptCacheEntries = "prompt_cache_entries"
    case prefillSize = "prefill_size"
    case parallel
    case preemption
    case memoryLimitMB = "memory_limit_mb"
    case defaultReasoningEffort = "default_reasoning_effort"
    case reasoningEffort = "reasoning_effort"
  }

  public init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    try self.init(
      prefillBackend: values.decodeIfPresent(PrefillBackend.self, forKey: .prefillBackend),
      languageOnly: values.decodeIfPresent(Bool.self, forKey: .languageOnly) ?? false,
      adapter: values.decodeIfPresent(String.self, forKey: .adapter),
      draftModel: values.decodeIfPresent(String.self, forKey: .draftModel),
      speculation: values.decodeIfPresent(Speculation.self, forKey: .speculation),
      streamExperts: values.decodeIfPresent(Bool.self, forKey: .streamExperts) ?? false,
      turboKV: values.decodeIfPresent(Bool.self, forKey: .turboKV) ?? false,
      turboKVBits: values.decodeIfPresent(TurboPrecision.self, forKey: .turboKVBits),
      kvBits: values.decodeIfPresent(AffineBits.self, forKey: .kvBits),
      kvFormat: values.decodeIfPresent(KVFormat.self, forKey: .kvFormat),
      stateFormat: values.decodeIfPresent(StateFormat.self, forKey: .stateFormat),
      recurrentSnapshot: values.decodeIfPresent(RecurrentSnapshot.self, forKey: .recurrentSnapshot),
      activeKVDiskMB: values.decodeIfPresent(Int.self, forKey: .activeKVDiskMB),
      promptCacheDiskMB: values.decodeIfPresent(Int.self, forKey: .promptCacheDiskMB),
      promptCacheEntries: values.decodeIfPresent(Int.self, forKey: .promptCacheEntries),
      prefillSize: values.decodeIfPresent(Int.self, forKey: .prefillSize),
      parallel: values.decodeIfPresent(Int.self, forKey: .parallel),
      preemption: values.decodeIfPresent(Bool.self, forKey: .preemption) ?? false,
      memoryLimitMB: values.decodeIfPresent(Int.self, forKey: .memoryLimitMB),
      defaultReasoningEffort: values.decodeIfPresent(
        ReasoningEffort.self, forKey: .defaultReasoningEffort),
      reasoningEffort: values.decodeIfPresent(ReasoningEffort.self, forKey: .reasoningEffort)
    )
    adapterDigest = try values.decodeIfPresent(String.self, forKey: .adapterDigest)
    mtpTarget = try values.decodeIfPresent(ModelTarget.self, forKey: .mtpTarget)
    dflashTarget = try values.decodeIfPresent(ModelTarget.self, forKey: .dflashTarget)
    expertTarget = try values.decodeIfPresent(ModelTarget.self, forKey: .expertTarget)
  }
}

// MARK: - Chat model execution

extension ChatLoadOptions {
  /// The broker replaces any client value before it sends the options to the model host.
  public mutating func resolveMTPVision(
    for target: ModelDescriptor, hasSafetensors: (String) throws -> Bool
  ) rethrows {
    guard speculation == .mtp else {
      mtpTarget = nil
      return
    }
    // The GGUF catalog checks the local projector before advertising vision.
    guard !languageOnly, target.capabilities.vision,
      try target.path.lowercased().hasSuffix(".gguf") || hasSafetensors(target.path)
    else {
      mtpTarget = .text
      return
    }
    mtpTarget = .vision
  }

  public var usesVisionMTP: Bool { speculation == .mtp && mtpTarget == .vision }

  public mutating func resolveDFlashVision(
    for target: ModelDescriptor, compatible: (ModelDescriptor) throws -> Bool
  ) rethrows {
    dflashTarget = nil
    guard usesDFlash, !languageOnly, target.capabilities.vision, try compatible(target) else {
      return
    }
    dflashTarget = .vision
  }

  public var usesVisionDFlash: Bool { usesDFlash && !languageOnly && dflashTarget == .vision }

  public var supportsVisionDFlash: Bool {
    (parallel ?? 1) == 1 && !preemption && !streamExperts
      && (prefillBackend == nil || prefillBackend == .mlx)
      && !turboKV && kvBits == nil && kvFormat == nil && stateFormat != .bf16
      && recurrentSnapshot != .int8 && activeKVDiskMB == nil
      && (promptCacheDiskMB ?? 0) == 0 && (promptCacheEntries ?? 1) == 1
  }

  public mutating func resolveExpertVision(
    for target: ModelDescriptor, compatible: (ModelDescriptor) throws -> Bool
  ) rethrows {
    expertTarget = nil
    guard streamExperts, !languageOnly, target.capabilities.vision,
      supportsExpertStreaming, try compatible(target)
    else { return }
    expertTarget = .vision
  }

  public var usesVisionExperts: Bool { streamExperts && !languageOnly && expertTarget == .vision }

  private var disablesVision: Bool { languageOnly || (streamExperts && !usesVisionExperts) }

  var loadsTextOnly: Bool {
    if disablesVision { return true }
    if speculation == .mtp { return mtpTarget == .text }
    if usesDFlash { return !usesVisionDFlash }
    return draftModel != nil
  }

  /// A foreground request can suspend normal work that already interrupted background work.
  public var suspendedSlots: Int {
    let interruptingPriorities = 2
    return preemption ? interruptingPriorities : 0
  }

  /// One additional request can wait for a running slot before it allocates a cache.
  public var connectionLimit: Int {
    let running = parallel ?? 1
    guard preemption else { return running }
    let extra = suspendedSlots + 1
    return min(running, Int.max - extra) + extra
  }

  public var supportsSparsePrefill: Bool {
    draftModel != nil && speculation == nil && !preemption && !streamExperts && !turboKV
      && (parallel ?? 1) == 1
  }

  public var supportsBatchedMTP: Bool {
    (parallel ?? 1) > 1 && supportsEmbeddedTextMTP
  }

  public var supportsEmbeddedTextMTP: Bool {
    speculation == .mtp && !usesVisionMTP && draftModel == nil && !preemption
      && (prefillBackend ?? .mlx) == .mlx
      && kvBits == nil && kvFormat != .nvfp4 && activeKVDiskMB == nil
      && adapter == nil && stateFormat != .bf16 && recurrentSnapshot != .int8
  }

  public var supportsExpertStreaming: Bool {
    !preemption && !turboKV && !usesCoreMLPrefill
      && speculation == nil && draftModel == nil
  }

  public var supportsQwen4ExpertDFlash2: Bool {
    speculation == .dflash2 && streamExperts && !usesVisionDFlash
      && !preemption && adapter == nil
      && (prefillBackend == nil || prefillBackend == .mlx)
      && !turboKV && kvBits == nil && activeKVDiskMB == nil
  }

  public var usesActiveDraft: Bool { activeKVDiskMB != nil && draftModel != nil }

  public var usesCompressedDraftTarget: Bool {
    draftModel != nil && (speculation == .standard || speculation == nil)
      && (kvBits != nil || turboKV) && kvFormat == nil && !preemption && !streamExperts
      && activeKVDiskMB == nil && adapter == nil
      && (prefillBackend ?? .mlx) == .mlx && stateFormat == nil && recurrentSnapshot == nil
  }

  public var usesPairedCacheEstimate: Bool {
    usesPairedStoredDraftSnapshots || usesActiveDraft || usesCompressedDraftTarget
  }

  public static let pairedStoredDraftTokens = 4

  public var usesPairedStoredDraftSnapshots: Bool {
    draftModel != nil && (speculation == nil || speculation == .standard)
      && (kvFormat == .bf16 || kvFormat == .int8) && (promptCacheDiskMB ?? 0) > 0
      && !preemption && !turboKV && !streamExperts
      && kvBits == nil && (stateFormat ?? .fp32) == .fp32
      && (recurrentSnapshot ?? .exact) == .exact && activeKVDiskMB == nil
      && adapter == nil && (prefillBackend ?? .mlx) == .mlx
  }

  public var usesCoreMLPrefill: Bool {
    prefillBackend == .coreML || prefillBackend == .coreMLSplit
  }

  public func coreMLBundle(for modelPath: String) -> URL? {
    guard usesCoreMLPrefill else { return nil }
    return URL(fileURLWithPath: modelPath, isDirectory: true).appendingPathComponent(
      prefillBackend == .coreMLSplit ? "prefill.swiftlmsplit" : "prefill.mlmodelc")
  }

  public var prefillDisplayName: String? {
    prefillBackend == .specPrefill ? "SpecPrefill" : prefillBackend?.rawValue
  }

  public var speculationDisplayName: String? {
    switch speculation {
    case .dflash: "DFlash"
    case .dflash2: "DFlash2"
    case .mtp: "MTP"
    case .standard, nil:
      draftModel != nil && prefillBackend != .specPrefill ? "standard" : nil
    }
  }

  public var draftModelLabel: String { draftOption.label }

  private var draftOption: (argument: String, label: String) {
    if prefillBackend == .specPrefill { return ("--spec-prefill-draft", "scoring model") }
    if speculation == .mtp { return ("--mtp-assistant-model", "assistant") }
    return ("--draft-model", "draft")
  }

  public var usesDFlash: Bool { speculation == .dflash || speculation == .dflash2 }

  public var requiresMemoryEstimate: Bool {
    usesDFlash || speculation == .mtp || preemption || streamExperts
      || prefillBackend == .specPrefill || activeKVDiskMB != nil || kvFormat != nil
      || stateFormat != nil || kvBits != nil || recurrentSnapshot != nil
  }

  private var decodingArguments: [String] {
    var arguments: [String] = []
    if usesDFlash { arguments.append("--dflash") }
    if speculation == .mtp { arguments.append("--mtp") }
    if preemption { arguments.append("--preemption") }
    if streamExperts { arguments.append("--stream-experts") }
    if let kvBits { arguments += ["--kv-bits", String(kvBits.rawValue)] }
    if let kvFormat { arguments.append("--\(kvFormat.rawValue)-kv") }
    if let stateFormat { arguments += ["--state-format", stateFormat.rawValue] }
    if let recurrentSnapshot { arguments += ["--recurrent-snapshot", recurrentSnapshot.rawValue] }
    if let turboKVBits {
      arguments += ["--turbo-kv-bits", turboKVBits.argument]
    } else if turboKV {
      arguments.append("--turbo-kv")
    }
    return arguments
  }

  public func swiftLMArguments(for modelPath: String) -> [String] {
    var arguments: [String] = []
    if disablesVision {
      arguments.append("--no-vision")
    } else if usesVisionMTP || usesVisionDFlash || usesVisionExperts {
      arguments.append("--vision")
    }
    if let adapter { arguments += ["--adapter", adapter] }
    if let adapterDigest { arguments += ["--adapter-digest", adapterDigest] }
    if let bundle = coreMLBundle(for: modelPath) {
      arguments += ["--coreml-prefill", bundle.path]
    }
    arguments += decodingArguments
    arguments += diskArguments
    arguments += draftArguments
    if let promptCacheEntries {
      arguments += ["--prompt-cache-entries", String(promptCacheEntries)]
    }
    if let prefillSize {
      arguments += ["--prefill-size", String(prefillSize)]
    }
    if let parallel {
      arguments += ["--parallel", String(parallel)]
    }
    if let memoryLimitMB {
      arguments += ["--mem-limit", String(memoryLimitMB)]
    }
    return arguments + reasoningArguments
  }

  private var diskArguments: [String] {
    var arguments: [String] = []
    if let activeKVDiskMB {
      arguments += ["--active-kv-disk-mb", String(activeKVDiskMB)]
    }
    if let promptCacheDiskMB {
      arguments += ["--prompt-cache-disk-mb", String(promptCacheDiskMB)]
    }
    return arguments
  }

  private var draftArguments: [String] {
    guard let draftModel else { return [] }
    let arguments = [draftOption.argument, draftModel]
    guard usesPairedStoredDraftSnapshots || usesCompressedDraftTarget || usesActiveDraft else {
      return arguments
    }
    return arguments + ["--num-draft-tokens", String(Self.pairedStoredDraftTokens)]
  }

  private var reasoningArguments: [String] {
    var arguments: [String] = []
    if let defaultReasoningEffort {
      arguments += ["--default-reasoning-effort", defaultReasoningEffort.rawValue]
    }
    if let reasoningEffort {
      arguments += ["--reasoning-effort", reasoningEffort.rawValue]
    }
    return arguments
  }
}
