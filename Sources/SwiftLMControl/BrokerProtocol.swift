//
//  BrokerProtocol.swift
//  SwiftLMControl
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//
//  Wire protocol for the broker's XPC control surface. The Codable enums
//  here are the single source of truth shared by `lmd-serve` (server)
//  and the first-party Swift CLIs (`lmd`, `lmd-tui`) via `BrokerClient`.
//
//  This protocol is in-process loopback only. External HTTP callers
//  (clyde and friends) keep talking to Hummingbird; their JSON shape is
//  defined at the route handlers, not here.
//

import Foundation
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime

/// Mach service name registered by the LaunchAgent and the only way
/// in-process Swift callers locate the broker. Bumping this string is a
/// breaking change for installed plists.
///
/// `LMD_CONTROL_SERVICE` overrides it so an isolated test LaunchAgent can
/// register a distinct Mach service (`io.goodkind.lmd.control.test`) and run
/// alongside the production daemon. Unset in production, where it defaults to
/// the canonical name, so the production daemon and CLI are unaffected.
public let brokerXPCServiceName =
  ProcessInfo.processInfo.environment["LMD_CONTROL_SERVICE"] ?? "io.goodkind.lmd.control"

// MARK: - Request

/// Every request the CLI/TUI can issue to the broker over XPC.
///
/// Keep cases small and unambiguous. Prefer adding a new case to
/// overloading an existing one with optional fields. The handler-side
/// switch is the contract.
public enum BrokerRequest: Codable, Sendable {
  case embed(model: String, inputs: [String])
  case events
  case health
  case loaded
  /// Request the merged broker metrics snapshot (counters, gauges,
  /// histograms, per-helper sources, and the recent-traces ring buffer)
  /// as the same JSON the `/swiftlmd/metrics` HTTP route serves.
  case metrics
  case preload(request: ModelLoadRequest)
  case promptCache(model: String, clear: Bool)
  case pullSelected(slug: String, selection: HubSelection)
  case pullStart(slug: String)
  case searchHub(query: String, format: HubSelection.Format?, draftsOnly: Bool, limit: Int)
  case unload(request: ModelUnloadRequest)
}

// MARK: - Response

/// Every response (or streamed frame) the broker can send.
///
/// `pullEvent` is special: a `pullStart` request opens a session whose
/// reply stream emits one `pullEvent` per progress notification, then
/// terminates with `pullCompleted` or `error`.
public enum BrokerResponse: Codable, Sendable {
  case embeddings([[Float]])
  case error(BrokerError)
  case event(BrokerEvent)
  case hubMatches([HubSelection.Match])
  case loaded(LoadedSnapshot)
  /// The merged metrics snapshot JSON bytes (same shape as `/swiftlmd/metrics`).
  case metricsJSON(Data)
  case ok
  case preloaded(ModelLoadResponse)
  case promptCacheJSON(Data)
  case pullCompleted(slug: String, destination: String)
  case pullEvent(PullEvent)
  case unloaded(ModelUnloadResponse)
}

// MARK: - Payload types

public struct ModelLoadRequest: Codable, Sendable, Equatable {
  public let model: String
  public let identifier: String?
  public let contextLength: Int?
  public let evalBatchSize: Int?
  public let flashAttention: Bool?
  public let offloadKVCacheToGPU: Bool?
  public let gpu: String?
  public let ttlSeconds: Int?
  public let priority: Int?
  public let pinned: Bool
  public let estimateOnly: Bool
  public let echoLoadConfig: Bool
  public let chat: ChatLoadOptions?

  public init(
    model: String,
    identifier: String? = nil,
    contextLength: Int? = nil,
    evalBatchSize: Int? = nil,
    flashAttention: Bool? = nil,
    offloadKVCacheToGPU: Bool? = nil,
    gpu: String? = nil,
    ttlSeconds: Int? = nil,
    priority: Int? = nil,
    pinned: Bool = false,
    estimateOnly: Bool = false,
    echoLoadConfig: Bool = false,
    chat: ChatLoadOptions? = nil
  ) {
    self.model = model
    self.identifier = identifier
    self.contextLength = contextLength
    self.evalBatchSize = evalBatchSize
    self.flashAttention = flashAttention
    self.offloadKVCacheToGPU = offloadKVCacheToGPU
    self.gpu = gpu
    self.ttlSeconds = ttlSeconds
    self.priority = priority
    self.pinned = pinned
    self.estimateOnly = estimateOnly
    self.echoLoadConfig = echoLoadConfig
    self.chat = chat
  }

  enum CodingKeys: String, CodingKey {
    case model
    case identifier
    case contextLength = "context_length"
    case evalBatchSize = "eval_batch_size"
    case flashAttention = "flash_attention"
    case offloadKVCacheToGPU = "offload_kv_cache_to_gpu"
    case gpu
    case ttlSeconds = "ttl"
    case priority
    case pinned
    case estimateOnly = "estimate_only"
    case echoLoadConfig = "echo_load_config"
    case chat
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    try self.init(
      model: fields.decode(String.self, forKey: .model),
      identifier: fields.decodeIfPresent(String.self, forKey: .identifier),
      contextLength: fields.decodeIfPresent(Int.self, forKey: .contextLength),
      evalBatchSize: fields.decodeIfPresent(Int.self, forKey: .evalBatchSize),
      flashAttention: fields.decodeIfPresent(Bool.self, forKey: .flashAttention),
      offloadKVCacheToGPU: fields.decodeIfPresent(Bool.self, forKey: .offloadKVCacheToGPU),
      gpu: fields.decodeIfPresent(String.self, forKey: .gpu),
      ttlSeconds: fields.decodeIfPresent(Int.self, forKey: .ttlSeconds),
      priority: fields.decodeIfPresent(Int.self, forKey: .priority),
      pinned: fields.decodeIfPresent(Bool.self, forKey: .pinned) ?? false,
      estimateOnly: fields.decodeIfPresent(Bool.self, forKey: .estimateOnly) ?? false,
      echoLoadConfig: fields.decodeIfPresent(Bool.self, forKey: .echoLoadConfig) ?? false,
      chat: fields.decodeIfPresent(ChatLoadOptions.self, forKey: .chat)
    )
  }

  public func resolvedConfig(
    for target: ModelDescriptor,
    maxParallel: Int,
    resolve: (String) -> ModelDescriptor?,
    sameTokenizer: (String, String) -> Bool
  ) throws -> ModelLoadConfig {
    var options = chat
    var draftBytes: Int64?
    if let chat {
      try validate(chat, for: target, maxParallel: maxParallel)
      guard chat.defaultReasoningEffort == nil || chat.reasoningEffort == nil else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Choose either default_reasoning_effort or reasoning_effort.")
      }
      let automaticID = "incoai/Qwen4-35B-A3B-DFlash2"
      let draftID = chat.draftModel ?? (chat.speculation == .dflash2 ? automaticID : nil)
      if let id = draftID {
        guard let draft = resolve(id) else {
          throw BrokerError(kind: .modelNotFound, message: "unknown draft model \(id)")
        }
        guard draft.kind == .chat, draft.id != target.id,
          draft.sizeBytes > 0, draft.sizeBytes <= Int64.max - target.sizeBytes
        else {
          throw BrokerError(kind: .invalidRequest, message: "select a separate chat draft model")
        }
        if chat.prefillBackend == .specPrefill, draft.path.lowercased().hasSuffix(".gguf") {
          throw BrokerError(kind: .invalidRequest, message: "Select an MLX scoring model.")
        }
        if chat.speculation == .mtp, draft.path.lowercased().hasSuffix(".gguf") {
          throw BrokerError(kind: .invalidRequest, message: "Select an MLX MTP assistant.")
        }
        // MTP assistants use the target tokenizer and may omit their own tokenizer.
        guard
          chat.speculation == .dflash2 || chat.speculation == .mtp
            || sameTokenizer(target.path, draft.path)
        else {
          throw BrokerError(
            kind: .invalidRequest, message: "target and draft need identical tokenizer.json files")
        }
        options?.draftModel = draft.path
        draftBytes = draft.sizeBytes
      }
    }
    return ModelLoadConfig(
      identifier: identifier,
      contextLength: contextLength,
      evalBatchSize: evalBatchSize,
      flashAttention: flashAttention,
      offloadKVCacheToGPU: offloadKVCacheToGPU,
      gpu: gpu,
      ttlSeconds: ttlSeconds,
      priority: priority,
      pinned: pinned,
      chat: options,
      draftBytes: draftBytes
    ).normalized(for: target.kind)
  }

  private func validateExpertStreaming(_ options: ChatLoadOptions, for target: ModelDescriptor)
    throws
  {
    guard options.streamExperts else { return }
    guard !target.path.lowercased().hasSuffix(".gguf") else {
      throw BrokerError(
        kind: .invalidRequest, message: "Expert streaming requires a Qwen4 safetensors checkpoint.")
    }
    guard !target.capabilities.vision || options.languageOnly else {
      throw BrokerError(
        kind: .invalidRequest, message: "Use language_only to stream experts from a vision model.")
    }
    guard options.supportsExpertStreaming else {
      throw BrokerError(
        kind: .invalidRequest,
        message:
          "Use one MLX slot without speculation, preemption or TurboQuant for expert streaming.")
    }
  }

  private func validatePrefill(_ options: ChatLoadOptions, for target: ModelDescriptor) throws {
    if options.preemption,
      options.prefillBackend == .coreML || options.turboKV || options.speculation == .mtp
    {
      throw BrokerError(
        kind: .invalidRequest,
        message: "Preemption requires batched generation without Core ML, TurboQuant or MTP.")
    }
    if options.speculation == .mtp, options.draftModel != nil,
      target.path.lowercased().hasSuffix(".gguf")
    {
      throw BrokerError(kind: .invalidRequest, message: "GGUF MTP uses its embedded head.")
    }
    if options.turboKV == true {
      guard options.speculation == nil, options.draftModel == nil, contextLength == nil,
        options.prefillBackend != .coreML, !target.capabilities.vision || options.languageOnly
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Use TurboQuant with MLX text generation, without speculation or a context cap.")
      }
    }
    if options.prefillBackend == .specPrefill {
      guard options.supportsSparsePrefill, !target.path.lowercased().hasSuffix(".gguf"),
        !target.capabilities.vision || options.languageOnly
      else { throw BrokerError(kind: .invalidRequest, message: "Check the SpecPrefill models.") }
    }
    if options.prefillBackend == .coreML {
      guard options.speculation == nil, options.draftModel == nil, (options.parallel ?? 1) == 1,
        contextLength == nil, !target.capabilities.vision,
        !target.path.lowercased().hasSuffix(".gguf")
      else {
        throw BrokerError(
          kind: .invalidRequest,
          message: "Core ML prefill requires one MLX text slot without a draft or context cap.")
      }
    }
  }

  private func validate(
    _ options: ChatLoadOptions, for target: ModelDescriptor, maxParallel: Int
  ) throws {
    guard target.kind == .chat else {
      throw BrokerError(kind: .invalidRequest, message: "chat options require a chat model")
    }
    if let parallel = options.parallel, !(1...maxParallel).contains(parallel) {
      throw BrokerError(kind: .invalidRequest, message: "parallel must be 1 through \(maxParallel)")
    }
    if let draftModel = options.draftModel,
      draftModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    {
      throw BrokerError(kind: .invalidRequest, message: "draft_model needs a local model ID")
    }
    if let promptCacheEntries = options.promptCacheEntries, promptCacheEntries < 1 {
      throw BrokerError(kind: .invalidRequest, message: "prompt_cache_entries must be positive")
    }
    if let prefillSize = options.prefillSize, prefillSize < 1 {
      throw BrokerError(kind: .invalidRequest, message: "prefill_size must be positive")
    }
    try validateExpertStreaming(options, for: target)
    try validatePrefill(options, for: target)
    if options.speculation == .standard, options.draftModel == nil {
      throw BrokerError(kind: .invalidRequest, message: "standard speculation needs draft_model")
    }
    let bytesPerMiB = 1_048_576
    if let quota = options.promptCacheDiskMB {
      guard quota >= 0, quota <= Int.max / bytesPerMiB else {
        throw BrokerError(kind: .invalidRequest, message: "prompt_cache_disk_mb is out of range")
      }
      if quota > 0, options.speculation != .dflash2, options.prefillBackend != .specPrefill,
        options.draftModel != nil || options.speculation != nil
      {
        throw BrokerError(
          kind: .invalidRequest, message: "Disable disk caching for MTP or standard speculation.")
      }
    }
    if let memoryLimitMB = options.memoryLimitMB,
      memoryLimitMB < 1 || memoryLimitMB > Int.max / bytesPerMiB
    {
      throw BrokerError(kind: .invalidRequest, message: "memory_limit_mb is out of range")
    }
  }
}

public struct ModelUnloadRequest: Codable, Sendable, Equatable {
  public let model: String?
  public let identifier: String?
  public let all: Bool

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    try self.init(
      model: fields.decodeIfPresent(String.self, forKey: .model),
      identifier: fields.decodeIfPresent(String.self, forKey: .identifier),
      all: fields.decodeIfPresent(Bool.self, forKey: .all) ?? false
    )
  }

  public init(model: String? = nil, identifier: String? = nil, all: Bool = false) {
    self.model = model
    self.identifier = identifier
    self.all = all
  }
}

public struct ModelLoadResponse: Codable, Sendable, Equatable {
  public let type: String
  public let instanceID: String
  public let loadTimeSeconds: Double
  public let status: String
  public let canLoad: Bool?
  public let estimatedTotalMemoryGB: Double?
  public let reservationBytes: Int64?
  public let estimatedGPUMemoryGB: Double?
  public let memoryEstimate: ChatMemoryEstimate?
  public let loadConfig: ModelLoadConfig?

  public init(
    type: String,
    instanceID: String,
    loadTimeSeconds: Double,
    status: String,
    canLoad: Bool? = nil,
    estimatedTotalMemoryGB: Double? = nil,
    reservationBytes: Int64? = nil,
    estimatedGPUMemoryGB: Double? = nil,
    memoryEstimate: ChatMemoryEstimate? = nil,
    loadConfig: ModelLoadConfig? = nil
  ) {
    self.type = type
    self.instanceID = instanceID
    self.loadTimeSeconds = loadTimeSeconds
    self.status = status
    self.canLoad = canLoad
    self.estimatedTotalMemoryGB = estimatedTotalMemoryGB
    self.reservationBytes = reservationBytes
    self.estimatedGPUMemoryGB = estimatedGPUMemoryGB
    self.memoryEstimate = memoryEstimate
    self.loadConfig = loadConfig
  }

  enum CodingKeys: String, CodingKey {
    case type
    case instanceID = "instance_id"
    case loadTimeSeconds = "load_time_seconds"
    case status
    case canLoad = "can_load"
    case estimatedTotalMemoryGB = "estimated_total_memory_gb"
    case reservationBytes = "reservation_bytes"
    case estimatedGPUMemoryGB = "estimated_gpu_memory_gb"
    case memoryEstimate = "memory_estimate"
    case loadConfig = "load_config"
  }
}

public struct ModelUnloadResponse: Codable, Sendable, Equatable {
  public let status: String
  public let modelIDs: [String]

  public init(status: String, modelIDs: [String]) {
    self.status = status
    self.modelIDs = modelIDs
  }

  enum CodingKeys: String, CodingKey {
    case status
    case modelIDs = "model_ids"
  }
}

/// Snapshot of every model currently loaded into the router. Mirrors
/// the JSON shape the Hummingbird `/swiftlmd/loaded` route serves so
/// HTTP and XPC clients see the same numbers.
public struct LoadedSnapshot: Codable, Sendable {
  public let allocatedGB: Double
  /// Live free system memory at snapshot time, in gigabytes.
  public let availableGB: Double?
  /// Memory the broker keeps free at all times, in gigabytes.
  public let reserveGB: Double?
  public let models: [LoadedModel]

  public init(
    allocatedGB: Double,
    availableGB: Double? = nil,
    reserveGB: Double? = nil,
    models: [LoadedModel]
  ) {
    self.allocatedGB = allocatedGB
    self.availableGB = availableGB
    self.reserveGB = reserveGB
    self.models = models
  }

  enum CodingKeys: String, CodingKey {
    case allocatedGB = "allocated_gb"
    case availableGB = "available_gb"
    case reserveGB = "reserve_gb"
    case models
  }

  public struct LoadedModel: Codable, Sendable {
    public let modelID: String
    public let catalogID: String?
    public let sizeGB: Double
    public let memory: BackendStats?
    public let lastUsed: Date
    public let inFlightRequests: Int
    public let kind: String
    public let identifier: String?
    public let contextLength: Int?
    public let ttlSeconds: Int?
    public let loadConfig: ModelLoadConfig?
    public let capabilities: ModelCapabilities

    public init(
      modelID: String,
      sizeGB: Double,
      lastUsed: Date,
      inFlightRequests: Int,
      kind: String,
      catalogID: String? = nil,
      memory: BackendStats? = nil,
      identifier: String? = nil,
      contextLength: Int? = nil,
      ttlSeconds: Int? = nil,
      loadConfig: ModelLoadConfig? = nil,
      capabilities: ModelCapabilities = .textOnly
    ) {
      self.modelID = modelID
      self.catalogID = catalogID
      self.sizeGB = sizeGB
      self.memory = memory
      self.lastUsed = lastUsed
      self.inFlightRequests = inFlightRequests
      self.kind = kind
      self.identifier = identifier
      self.contextLength = contextLength
      self.ttlSeconds = ttlSeconds
      self.loadConfig = loadConfig
      self.capabilities = capabilities
    }

    enum CodingKeys: String, CodingKey {
      case modelID = "model_id"
      case catalogID = "catalog_id"
      case sizeGB = "size_gb"
      case memory
      case lastUsed = "last_used"
      case inFlightRequests = "in_flight_requests"
      case kind
      case identifier
      case contextLength = "context_length"
      case ttlSeconds = "ttl"
      case loadConfig = "load_config"
      case capabilities
    }
  }
}

/// One progress frame from a `pullStart` stream. `progress` carries the
/// raw line emitted by the downloader so the CLI can render it without
/// the broker having to parse percentages.
public enum PullEvent: Codable, Sendable {
  case started(slug: String, destination: String)
  case progress(line: String)
}

/// Structured failure envelope. `kind` is a stable machine token; HTTP
/// callers see the equivalent `type` field in the JSON error envelope.
public struct BrokerError: Codable, Sendable, Error {
  public let kind: Kind
  public let message: String

  public init(kind: Kind, message: String) {
    self.kind = kind
    self.message = message
  }

  public enum Kind: String, Codable, Sendable {
    case invalidRequest = "invalid_request"
    case modelNotFound = "model_not_found"
    case wrongKindForChat = "wrong_kind_for_chat"
    case wrongKindForEmbedding = "wrong_kind_for_embedding"
    case capacityExceeded = "capacity_exceeded"
    case servicePaused = "service_paused"
    case launchFailed = "launch_failed"
    case embeddingFailed = "embedding_failed"
    case notConfigured = "not_configured"
    case pullFailed = "pull_failed"
    case unauthorized = "unauthorized"
    case internalError = "internal_error"
  }
}
