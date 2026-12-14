//
//  SwiftLMD.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//
//  lmd-serve: persistent broker daemon.
//
//  Owns SwiftLM lifecycle, the model catalog, the router/eviction
//  policy and sensor sampling (formerly swiftmon). Fan control is disabled
//  during the current moratorium.
//  Exposes an OpenAI-compatible HTTP API on port 5400 by default.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import LMDServeSupport
import MLXLLM
import SwiftLMControl
import SwiftLMCore
import SwiftLMEmbed
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMMonitor
import SwiftLMRuntime
import SwiftLMTrace
import Synchronization

// The OTLP export arm is SwiftPM-only; the Tuist project omits it (and swift-otel's
// C-module tree) so generation stays clean. The guard compiles it out there.
#if canImport(SwiftLMMetricsOTel)
  import SwiftLMMetricsOTel
#endif

// File-scope os.Logger. `@main` mode forbids top-level expressions, so
// the `AppLogger.bootstrap` call lives inside `SwiftLMD.main()` below.
// The `log` handle itself is a constant and is safe to create at file
// scope; it will be usable immediately after bootstrap runs at startup.
private let log = AppLogger.logger(category: "Broker")
private let signposter = AppLogger.signposter()

// MARK: - Defaults

// Per-model spawn log. Rotated per-boot. Lives under the user's
// Application Support for the bundle so it survives repo moves.
let defaultLogPath: String = {
  let home = NSHomeDirectory()
  return "\(home)/Library/Application Support/io.goodkind.lmd/logs/lmd-serve.log"
}()

// MARK: - Shared timestamp formatter
//
// Used for serializing `last_used` timestamps in JSON API responses.
// NOT a logging helper. Use `log.*` for events.

nonisolated(unsafe) let isoFormatter: ISO8601DateFormatter = {
  let f = ISO8601DateFormatter()
  f.formatOptions = [.withInternetDateTime]
  return f
}()

// MARK: - Router event helper

/// Publish a typed router lifecycle event to the shared bus.
func publishRouterEvent(_ event: RouterLifecycleEvent) {
  Task { await EventBus.shared.publish(BrokerEvent(routerEvent: event)) }
}

// MARK: - Legacy `slog` shim
//
// Routes the broker's existing `slog("...")` call sites through the
// unified `os.Logger` at `.notice` level so operators tail via
// `log stream --subsystem io.goodkind.lmd --info`. Kept as a helper
// because older lifecycle call sites still emit plain text status messages.
//
// Messages are marked `.public` because the broker does not handle
// user prompt text through this channel. It only carries lifecycle
// traces. New first-party code writes events via `log.<level>(...)`
// with per-value privacy annotations per Rule 3.
func slog(_ message: String) {
  log.notice("\(message, privacy: .public)")
}

/// Absolute path to a binary installed beside this broker. The broker, the
/// model host, and the shared metallib all live in the same install bin dir, so
/// the host child loads MLX's metallib from its cwd the way the chat subprocess
/// does today. Falls back to the bare name when the executable path cannot be
/// resolved, which lets PATH lookup handle a development run.
func resolveSiblingBinaryPath(_ name: String) -> String {
  guard let executableURL = Bundle.main.executableURL?.resolvingSymlinksInPath() else {
    return name
  }
  return executableURL.deletingLastPathComponent().appendingPathComponent(name).path
}

/// Resolve the tuning bundle for one embedding-host spawn, log the chosen
/// values, and publish them as gauges so a bench run records what the spawn
/// actually used. Explicit config values win; auto values derive from the
/// free-memory reading taken at spawn time.
func resolveEmbeddingHostTuning(
  config: BrokerConfig,
  freeMemoryBytes: Int64,
  modelID: String
) -> EmbeddingHostTuning {
  let cacheBytes = EmbeddingTuningResolver.resolveCacheLimitBytes(
    explicitGB: config.mlxCacheLimitGB,
    freeMemoryBytes: freeMemoryBytes
  )
  let perSlot = EmbeddingTuningResolver.transientBytesPerSlot(
    hiddenSize: EmbeddingTuningResolver.defaultHiddenSize,
    intermediateSize: EmbeddingTuningResolver.defaultIntermediateSize,
    dtypeBytes: EmbeddingTuningResolver.defaultDtypeBytes
  )
  let slotBudget = EmbeddingTuningResolver.resolveSlotBudget(
    explicit: config.embedBatchTokenBudget,
    cacheLimitBytes: cacheBytes,
    transientBytesPerSlot: perSlot
  )
  let tuning = EmbeddingHostTuning(
    cacheLimitBytes: cacheBytes,
    slotBudget: slotBudget,
    maxRows: config.embedBatchMaxRows,
    priorityMaxInputs: config.embedPriorityMaxInputs,
    priorityMaxTokens: config.embedPriorityMaxTokens,
    sliceMaxTokens: config.embedSliceMaxTokens,
    priorityLaneEnabled: config.embedPriorityLaneEnabled,
    maxConcurrentForwards: config.embeddingMaxConcurrency
  )
  let sliceLimit = tuning.sliceMaxTokens
  log.notice(
    "embedding.tuning_resolved model=\(modelID, privacy: .public) cache_bytes=\(tuning.cacheLimitBytes, privacy: .public) slot_budget=\(tuning.slotBudget, privacy: .public) max_rows=\(tuning.maxRows, privacy: .public) slice_max=\(sliceLimit, privacy: .public) forwards=\(tuning.maxConcurrentForwards, privacy: .public) lane=\(tuning.priorityLaneEnabled, privacy: .public)"
  )
  SwiftLMMetrics.setGauge(
    "lmd_embed_resolved_cache_limit_bytes",
    Double(tuning.cacheLimitBytes)
  )
  SwiftLMMetrics.setGauge(
    "lmd_embed_resolved_slot_budget",
    Double(tuning.slotBudget)
  )
  return tuning
}

func hostBackendKind(_ kind: SwiftLMTrace.BackendKind) -> SwiftLMHostProtocol.BackendKind {
  switch kind {
  case .chat:
    return .chat
  case .embedding:
    return .embedding
  case .video:
    return .video
  }
}

// MARK: - App state

final class LoadedAliasStore: @unchecked Sendable {
  private let lock = NSLock()
  private var aliases: [String: ModelDescriptor] = [:]

  func resolve(_ id: String) -> ModelDescriptor? {
    lock.lock()
    defer {
      lock.unlock()
    }
    return aliases[id]
  }

  func set(_ identifier: String?, descriptor: ModelDescriptor) {
    guard let identifier else {
      return
    }
    lock.lock()
    aliases[identifier] = descriptor
    lock.unlock()
  }

  func clear(modelID: String) {
    lock.lock()
    aliases = aliases.filter { $0.value.id != modelID }
    lock.unlock()
  }
}

/// Status and unload requests look up each model's current server and descriptor by ID.
final class HostServerStore: @unchecked Sendable {
  private let lock = NSLock()
  private var byModelID: [String: (model: ModelDescriptor, server: XPCModelServer)] = [:]

  func register(model: ModelDescriptor, server: XPCModelServer) throws {
    try lock.withLock {
      try Task.checkCancellation()
      byModelID[model.id] = (model, server)
    }
  }

  func remove(modelID: String, matching server: XPCModelServer? = nil) {
    lock.lock()
    defer { lock.unlock() }
    if let server, byModelID[modelID]?.server !== server { return }
    byModelID.removeValue(forKey: modelID)
  }

  func server(forModelID modelID: String) -> XPCModelServer? {
    lock.lock()
    defer { lock.unlock() }
    return byModelID[modelID]?.server
  }

  // A host can remain in memory after the CLI deletes its model directory.
  func descriptor(for key: String) -> ModelDescriptor? {
    lock.lock()
    defer { lock.unlock() }
    return byModelID[key]?.model
      ?? byModelID.values.first { ModelCatalog.matches($0.model, id: key) }?.model
  }

  func metricsSnapshots() -> [MetricsSnapshot] {
    lock.lock()
    let servers = byModelID.values.map(\.server)
    lock.unlock()
    return servers.compactMap { $0.metricsSnapshot() }
  }
}

/// Everything the HTTP handlers need. The router is a `ModelRouter` actor.
final class BrokerState: @unchecked Sendable {
  let catalog: Mutex<ModelCatalog.Index>
  let router: ModelRouter
  let config: BrokerConfig
  let downloadCoordinator: HubDownloadCoordinator
  let responses = OpenAIResponses { try ReasoningKeyStore.resolve() }
  let usage: UsageStore
  let activity = RequestActivity()
  let engine = EngineControl()
  let mcp: MCPGateway?
  let profiles = ModelProfileStore()
  let aliasStore: LoadedAliasStore
  let pendingSpawns: PendingSpawns<XPCModelServer>
  let hostServers: HostServerStore

  init(
    catalog: sending ModelCatalog.Index,
    router: ModelRouter,
    config: BrokerConfig,
    aliasStore: LoadedAliasStore,
    pendingSpawns: PendingSpawns<XPCModelServer>,
    hostServers: HostServerStore
  ) throws {
    self.mcp = try MCPGateway.load(directory: config.dataDir)
    self.catalog = Mutex(catalog)
    self.router = router
    self.config = config
    self.downloadCoordinator = HubDownloadCoordinator()
    self.usage = UsageStore(dataDir: config.dataDir, enabled: config.usageEnabled)
    self.aliasStore = aliasStore
    self.pendingSpawns = pendingSpawns
    self.hostServers = hostServers
  }

  func refreshCatalog() {
    _ = catalog.withLock { $0.refresh() }
  }

  func resolve(id: String) -> ModelDescriptor? {
    let aliasID = aliasStore.resolve(id)?.id
    return catalog.withLock { $0.resolve(id: id, aliasID: aliasID) }
  }
}

// MARK: - OpenAI JSON schemas

struct OpenAIModelsResponse: Codable {
  let object: String
  let data: [ModelEntry]

  // swift-format-ignore: AlwaysUseLowerCamelCase
  // Field names mirror the OpenAI `/v1/models` wire format verbatim.
  struct ModelEntry: Codable {
    let id: String
    let object: String
    let created: Int
    let owned_by: String  // swiftlint:disable:this identifier_name
    let kind: String
    let capabilities: ModelCapabilities
    let reasoning: BackendReasoning?
  }
}

struct ChatCompletionRequest: Codable {
  let model: String
}

func brokerMetricsSnapshot(state: BrokerState) async -> MergedMetricsSnapshot {
  let routerSnapshot = await state.router.snapshot()
  let reading = await state.router.memoryReading()
  SwiftLMMetrics.setGauge("lmd_broker_loaded_models", Double(routerSnapshot.loaded.count))
  SwiftLMMetrics.setGauge("lmd_broker_allocated_bytes", Double(routerSnapshot.allocatedBytes))
  SwiftLMMetrics.setGauge("lmd_broker_available_bytes", Double(reading.availableBytes))
  SwiftLMMetrics.setGauge("lmd_broker_memory_under_pressure", reading.underPressure ? 1 : 0)
  state.engine.publishMetrics(activity: state.activity.snapshot(), models: routerSnapshot)
  let snapshots = [SwiftLMMetrics.sink.snapshot()] + state.hostServers.metricsSnapshots()
  return MetricsJSON.merge(snapshots)
}

func prometheusMetricsEnabled() -> Bool {
  let environment = ProcessInfo.processInfo.environment
  let keys = ["LMD_ENABLE_PROMETHEUS_METRICS", "LMD_ENABLE_METRICS"]
  for key in keys {
    guard let rawValue = environment[key] else {
      continue
    }
    if rawValue == "1" || rawValue.lowercased() == "true" {
      return true
    }
  }
  return false
}

struct ErrorEnvelope: Codable {
  let error: ErrorBody
  struct ErrorBody: Codable {
    let message: String
    let type: String
    let code: String?
  }
}

/// OpenAI `model` field: prefer HF style slug when we have one.
func openAIModelId(_ m: ModelDescriptor) -> String {
  m.slug ?? m.id
}

private func modelEntry(
  _ model: ModelDescriptor, state: BrokerState, profile: ModelProfile? = nil
) -> OpenAIModelsResponse.ModelEntry {
  let reasoning = state.hostServers.server(forModelID: model.id)?.reportedMemory?.reasoning
  return OpenAIModelsResponse.ModelEntry(
    id: profile?.id ?? openAIModelId(model),
    object: "model",
    created: Int(Date().timeIntervalSince1970),
    owned_by: model.slug?.split(separator: "/").first.map(String.init) ?? "local",
    kind: model.kind.rawValue,
    capabilities: model.capabilities,
    reasoning: reasoning.map { profile?.reasoning(for: $0) ?? $0 }
  )
}

private let bytesPerGigabyte = 1_073_741_824.0

private let httpStatusBadRequest = 400
private let httpNotFound = 404
private let httpBadGateway = 502
private let maximumChatRequestBytes = 104_857_600
private let httpUnavailable = 503
private let httpStatusConflict = 409
private let httpStatusTooManyRequests = 429

func idleCutoff(
  for candidate: EvictionCandidate,
  defaultChat: TimeInterval,
  defaultEmbedding: TimeInterval
) -> TimeInterval {
  if let ttlSeconds = candidate.loadConfig.ttlSeconds {
    return TimeInterval(ttlSeconds)
  }
  return candidate.isEmbedding ? defaultEmbedding : defaultChat
}

func brokerLoadedSnapshot(
  state: BrokerState,
  snap: ModelRouter.Snapshot,
  reading: MemoryReading,
  reserveBytes: Int64,
  includeCluster: Bool = false
) -> LoadedSnapshot {
  let entries = snap.loaded.map { candidate -> LoadedSnapshot.LoadedModel in
    let descriptor = state.hostServers.descriptor(for: candidate.modelID)
    let privateLaunch = !includeCluster && candidate.loadConfig.chat?.cluster != nil
    return LoadedSnapshot.LoadedModel(
      modelID: candidate.modelID,
      sizeGB: Double(candidate.sizeBytes) / bytesPerGigabyte,
      lastUsed: candidate.lastUsed,
      inFlightRequests: candidate.inFlightRequests,
      kind: descriptor?.kind.rawValue ?? (candidate.isEmbedding ? "embedding" : "chat"),
      catalogID: descriptor.map(openAIModelId),
      memory: candidate.memory,
      identifier: candidate.loadConfig.identifier,
      contextLength: candidate.loadConfig.contextLength,
      ttlSeconds: candidate.loadConfig.ttlSeconds,
      loadConfig: privateLaunch ? nil : candidate.loadConfig,
      capabilities: descriptor?.capabilities ?? .textOnly
    )
  }
  return LoadedSnapshot(
    allocatedGB: Double(snap.allocatedBytes) / bytesPerGigabyte,
    availableGB: Double(reading.availableBytes) / bytesPerGigabyte,
    reserveGB: Double(reserveBytes) / bytesPerGigabyte,
    models: entries
  )
}

private func sameTokenizer(_ target: String, _ draft: String) -> Bool {
  let targetPath = URL(fileURLWithPath: target).appendingPathComponent("tokenizer.json").path
  let draftPath = URL(fileURLWithPath: draft).appendingPathComponent("tokenizer.json").path
  let manager = FileManager.default
  return manager.isReadableFile(atPath: targetPath) && manager.isReadableFile(atPath: draftPath)
    && manager.contentsEqual(atPath: targetPath, andPath: draftPath)
}

func canLoadModel(
  state: BrokerState,
  descriptor: ModelDescriptor,
  config: ModelLoadConfig
) async -> Bool {
  let snap = await state.router.snapshot()
  if snap.loaded.contains(where: { $0.modelID == descriptor.id && $0.loadConfig == config }) {
    return true
  }
  return await state.router.canLoad(
    needing: state.router.reservationBytes(for: descriptor, config: config),
    requestorPriority: config.effectivePriority(for: descriptor.kind)
  )
}

private func streamedMemoryEstimate(
  _ target: ModelDescriptor, metadata: Data, contextLength: Int?, options: ChatLoadOptions
) throws -> ChatMemoryEstimate {
  let directory = URL(fileURLWithPath: target.path, isDirectory: true)
  return try ChatMemoryEstimate.estimateStreaming(
    metadata: metadata, modelBytes: target.sizeBytes, contextLength: contextLength, options: options
  ) {
    try ChatMemoryEstimate.ExpertStorage(Qwen4ExpertStreaming.inspect(directory: directory))
  }
}

private func validatePrefillBundle(_ descriptor: ModelDescriptor, config: ModelLoadConfig) throws {
  if let bundle = config.chat?.coreMLBundle(for: descriptor.path) {
    var directory: ObjCBool = false
    guard FileManager.default.fileExists(atPath: bundle.path, isDirectory: &directory),
      directory.boolValue
    else {
      throw BrokerError(
        kind: .notConfigured, message: "Provide the compiled prefill model at \(bundle.path).")
    }
  }
}

private func chatMemoryEstimate(
  for descriptor: ModelDescriptor, config: ModelLoadConfig
) throws -> ChatMemoryEstimate? {
  guard descriptor.kind == .chat else { return nil }
  try validatePrefillBundle(descriptor, config: config)
  let interval = signposter.beginInterval("chat.estimate", id: signposter.makeSignpostID())
  defer { signposter.endInterval("chat.estimate", interval) }
  func metadata(_ path: String) throws -> Data {
    let url = URL(fileURLWithPath: path).appendingPathComponent("config.json")
    return try Data(contentsOf: url)
  }
  do {
    if let cluster = config.chat?.cluster {
      return try ChatMemoryEstimate.estimateCluster(
        model: descriptor, options: cluster, contextLength: config.contextLength)
    }
    if descriptor.path.lowercased().hasSuffix(".gguf") {
      return try ChatMemoryEstimate.estimate(
        ggufAt: URL(fileURLWithPath: descriptor.path),
        contextLength: config.contextLength,
        options: config.chat,
        draftBytes: config.draftBytes ?? 0,
        draftMetadata: config.chat?.draftModel.map(metadata)
      )
    }
    if let options = config.chat, options.streamExperts {
      return try streamedMemoryEstimate(
        descriptor,
        metadata: metadata(descriptor.path),
        contextLength: config.contextLength,
        options: options)
    }
    return try decisionMemory(descriptor, config: config)
      ?? ChatMemoryEstimate.estimate(
        metadata: metadata(descriptor.path),
        modelBytes: descriptor.sizeBytes,
        contextLength: config.contextLength,
        options: config.chat,
        draftBytes: config.draftBytes ?? 0,
        draftMetadata: config.chat?.draftModel.map(metadata)
      )
  } catch ChatMemoryEstimate.EstimationError.unsupported(let reason) {
    if config.chat?.requiresMemoryEstimate == true {
      throw BrokerError(kind: .invalidRequest, message: reason)
    }
    log.info(
      "chat.estimate_weights_only model=\(descriptor.id, privacy: .public) reason=\(reason, privacy: .public)"
    )
    return nil
  } catch let error as Qwen4ExpertError {
    throw BrokerError(kind: .invalidRequest, message: error.localizedDescription)
  } catch let error as ChatMemoryEstimate.EstimationError {
    throw BrokerError(kind: .invalidRequest, message: error.description)
  } catch {
    throw BrokerError(kind: .invalidRequest, message: "Cannot read model metadata. \(error)")
  }
}

private func preloadModel(
  _ state: BrokerState, descriptor: ModelDescriptor, config: ModelLoadConfig?
) async throws {
  do {
    if descriptor.kind == .embedding {
      _ = try await state.router.routeEmbeddingAndBegin(descriptor, loadConfig: config)
      await state.router.embeddingRequestDone(modelID: descriptor.id)
    } else {
      _ = try await state.router.routeAndBegin(descriptor, loadConfig: config)
      await state.router.requestDone(modelID: descriptor.id)
    }
  } catch let error as ModelRouter.RouteError {
    if case .powerPaused(let reason) = error {
      throw brokerServicePausedError(reason: reason)
    }
    throw error
  }
}

func performModelLoad(
  state: BrokerState,
  request: ModelLoadRequest,
  allowCluster: Bool = false
) async throws -> ModelLoadResponse {
  guard allowCluster || request.chat?.cluster == nil else {
    throw BrokerError(kind: .invalidRequest, message: "Load cluster workers over XPC.")
  }
  guard let descriptor = state.resolve(id: request.model) else {
    throw BrokerError(kind: .modelNotFound, message: "unknown model \(request.model)")
  }
  var loadConfig = try request.resolvedConfig(
    for: descriptor,
    maxParallel: state.config.chatMaxConcurrency,
    resolve: state.resolve(id:),
    sameTokenizer: sameTokenizer
  )
  loadConfig.memoryEstimate = try chatMemoryEstimate(for: descriptor, config: loadConfig)
  do {
    try loadConfig.resolveAdapter(for: descriptor)
  } catch {
    throw BrokerError(
      kind: .invalidRequest, message: "Cannot load adapter. \(error.localizedDescription)")
  }
  let reservation = await state.router.reservationBytes(for: descriptor, config: loadConfig)
  let estimateGB = Double(reservation) / bytesPerGigabyte
  let canLoad = await canLoadModel(state: state, descriptor: descriptor, config: loadConfig)
  let instanceID = loadConfig.identifier ?? openAIModelId(descriptor)

  if request.estimateOnly {
    return ModelLoadResponse(
      type: descriptor.kind == .embedding ? "embedding" : "llm",
      instanceID: instanceID,
      loadTimeSeconds: 0,
      status: "estimated",
      canLoad: canLoad,
      estimatedTotalMemoryGB: estimateGB,
      reservationBytes: reservation,
      estimatedGPUMemoryGB: estimateGB,
      memoryEstimate: loadConfig.memoryEstimate,
      loadConfig: request.echoLoadConfig ? loadConfig : nil
    )
  }

  let startedAt = Date()
  // A benchmark preload can reuse a resident model with its existing draft and cache settings.
  let requested = request == ModelLoadRequest(model: request.model) ? nil : loadConfig
  try await preloadModel(state, descriptor: descriptor, config: requested)
  state.aliasStore.set(loadConfig.identifier, descriptor: descriptor)
  return ModelLoadResponse(
    type: descriptor.kind == .embedding ? "embedding" : "llm",
    instanceID: instanceID,
    loadTimeSeconds: Date().timeIntervalSince(startedAt),
    status: "loaded",
    loadConfig: request.echoLoadConfig ? loadConfig : nil
  )
}

func performModelUnload(
  state: BrokerState,
  request: ModelUnloadRequest
) async throws -> ModelUnloadResponse {
  if request.all {
    let modelIDs = await state.router.shutdownAll()
    return ModelUnloadResponse(status: "unloaded", modelIDs: modelIDs)
  }

  guard let key = request.model ?? request.identifier, !key.isEmpty else {
    throw BrokerError(kind: .invalidRequest, message: "missing `model`, `identifier`, or `all`")
  }
  guard
    let descriptor = state.hostServers.descriptor(for: key) ?? state.aliasStore.resolve(key)
      ?? state.resolve(id: key)
  else {
    throw BrokerError(kind: .modelNotFound, message: "unknown model \(key)")
  }
  await state.router.unload(modelID: descriptor.id)
  state.aliasStore.clear(modelID: descriptor.id)
  return ModelUnloadResponse(status: "unloaded", modelIDs: [descriptor.id])
}

// MARK: - Boot

@main
struct SwiftLMD {
  static func main() async throws {
    AppLogger.bootstrap(subsystem: "io.goodkind.lmd")
    // Install the OTLP export arm before bootstrapping the metrics plane, since
    // the multiplex is fixed at the first bootstrap. Gated on
    // OTEL_EXPORTER_OTLP_ENDPOINT; a no-op (and no extra factory) when unset.
    #if canImport(SwiftLMMetricsOTel)
      let otelExport = SwiftLMMetricsOTel.installExportIfEnabled(
        serviceName: "lmd-serve",
        sourceID: "broker"
      )
      SwiftLMMetrics.bootstrap(
        process: "lmd-serve",
        sourceID: "broker",
        extraFactories: otelExport.factory.map { [$0] } ?? []
      )
      // The broker is a long-lived daemon, so the exporter services run for the
      // process lifetime; pin the runner so it is not torn down early.
      _ = otelExport.runner
    #else
      SwiftLMMetrics.bootstrap(process: "lmd-serve", sourceID: "broker")
    #endif
    slog("swiftlmd v\(SwiftLMCore.version) starting")

    // Resolve configuration once, through the single typed seam. A missing or
    // invalid value fails fast here, naming every offending key, rather than
    // silently falling back to a guessed default. Swapping to a file-backed
    // source is a one-line change to the source passed below.
    let config: BrokerConfig
    do {
      config = try BrokerConfig(source: EnvironmentConfigSource())
    } catch {
      slog("ERROR: \(error)")
      exit(78)  // EX_CONFIG
    }

    // Build catalog
    let catalog = ModelCatalog.Index(catalog: ModelCatalog(roots: ModelCatalog.defaultRoots))
    let models = catalog.models
    slog("catalog: \(models.count) models discovered")
    for m in models.prefix(10) {
      let gb = Double(m.sizeBytes) / 1_073_741_824
      slog("  \(m.displayName) (\(String(format: "%.1f", gb)) GB)")
    }

    // Memory headroom and binary
    let reserveBytes = config.reserveBytes
    slog("memory: reserve=\(reserveBytes / 1_073_741_824) GB")

    // Watch system memory pressure. The probe reads the latest level on demand,
    // and the handler set below evicts idle models the moment memory turns
    // warning or critical.
    let pressureMonitor = MemoryPressureMonitor()
    pressureMonitor.start()
    let memoryProbe: MemoryProbe = {
      let mem = AvailableMemory.read()
      return MemoryReading(
        availableBytes: mem.availableBytes,
        underPressure: pressureMonitor.currentLevel() != .normal
      )
    }
    // Hand the resolved value to the lower-level module that owns the MLX
    // embedding cache cap, so that module no longer reads the environment.
    setConfiguredEmbeddingCacheLimitBytes(
      EmbeddingTuningResolver.resolveCacheLimitBytes(
        explicitGB: config.mlxCacheLimitGB,
        freeMemoryBytes: memoryProbe().availableBytes
      ))

    let binary = config.swiftlmBinary
    guard FileManager.default.isExecutableFile(atPath: binary) else {
      slog("ERROR: SwiftLM binary not executable at \(binary)")
      exit(1)
    }

    // The model host child lives beside this broker binary so it loads the same
    // metallib from cwd. Resolve it relative to this executable's directory.
    let hostBinaryPath = resolveSiblingBinaryPath("lmd-model-host")
    slog("host binary: \(hostBinaryPath)")

    // Reap model subprocesses orphaned by a previous broker that crashed or was
    // killed without draining its helpers. They reparent to launchd (ppid==1)
    // and hold GB. A live broker's own helpers have this broker as parent, so
    // ppid==1 never matches them.
    reapOrphanedModelProcesses()

    // Shared spawn collaborators. Created here so the embedding spawner closure
    // can capture them before `BrokerState` exists, then injected into the
    // state so the host listener and HTTP handlers see the same instances.
    let aliasStore = LoadedAliasStore()
    let pendingSpawns = PendingSpawns<XPCModelServer>()
    let hostServers = HostServerStore()

    // Router. `ModelRouter` writes its own structured logs directly.
    // The typed lifecycle hook only feeds the shared `EventBus` so
    // subscribers (`/swiftlmd/events`, future EventsTab) see state
    // transitions without a duplicate broker log line.
    let router = ModelRouter(
      reserveBytes: reserveBytes,
      memoryProbe: memoryProbe,
      automaticChatEstimate: { try decisionMemory($0, config: .default) },
      spawner: { model, kind, loadConfig in
        let embeddingTuning: EmbeddingHostTuning? =
          kind == .embedding
          ? resolveEmbeddingHostTuning(
            config: config,
            freeMemoryBytes: memoryProbe().availableBytes,
            modelID: model.id
          )
          : nil
        let server = XPCModelServer(
          descriptor: model,
          weightBytes: loadConfig.weightBytes(for: model),
          kind: hostBackendKind(kind),
          hostBinaryPath: hostBinaryPath,
          hostService: brokerHostServiceName,
          pending: pendingSpawns,
          swiftLMBinaryPath: kind == .chat ? binary : nil,
          swiftLMLogPath: kind == .chat ? defaultLogPath : nil,
          contextLength: kind == .chat ? loadConfig.chatContextLength : nil,
          chatOptions: kind == .chat ? loadConfig.chat : nil,
          videoSamplingFPS: kind == .video ? model.capabilities.videoSamplingFPS : nil,
          embeddingTuning: embeddingTuning
        )
        try hostServers.register(model: model, server: server)
        do {
          try server.spawn()
          try await server.waitReady()
        } catch {
          server.shutdown()
          hostServers.remove(modelID: model.id, matching: server)
          throw error
        }
        return server
      },
      chatMaxConcurrency: config.chatMaxConcurrency,
      embeddingMaxConcurrency: config.embeddingMaxConcurrency,
      eventSink: { event in
        switch event {
        case .modelReleased(let modelID, _):
          hostServers.remove(modelID: modelID)
        case .modelUnloaded(let modelID, _),
          .modelEvicted(let modelID, _),
          .modelPreempted(let modelID, _),
          .modelLoadCancelled(let modelID, _, _):
          aliasStore.clear(modelID: modelID)
          hostServers.remove(modelID: modelID)
        default:
          break
        }
        publishRouterEvent(event)
      }
    )

    let state = try BrokerState(
      catalog: catalog,
      router: router,
      config: config,
      aliasStore: aliasStore,
      pendingSpawns: pendingSpawns,
      hostServers: hostServers
    )

    // React to memory pressure the instant the system reports it, ahead of the
    // periodic sweep below.
    pressureMonitor.setOnChange { level in
      if level != .normal {
        Task { await router.enforceHeadroom() }
      }
    }

    // Battery throttle: graded levels with a single wide release. `mild` is a
    // plain band that slows embeddings while charge sits in LMD_BATTERY_MILD_PCT
    // (default 35) down to LMD_BATTERY_THROTTLE_PCT (default 20). Battery-driven
    // `hard` is the stop: at LMD_BATTERY_THROTTLE_PCT or below it refuses new
    // chat and embedding requests, and it holds until charge recovers to
    // LMD_BATTERY_RESUME_PCT (default 80). Low Power Mode also forces `hard`,
    // even at high charge, and releasing Low Power Mode falls back to the
    // battery-derived level instead of using the battery resume hold. When
    // LMD_BATTERY_HIGHPOWER_OVERRIDE is on, AC power in High Power energy mode
    // lifts the `hard` stop (the `mild` band still applies). Mirrors the
    // memory-pressure monitor.
    let powerConfig = PowerMonitor.Config(
      engagePct: config.batteryThrottlePct,
      mildEngagePct: config.batteryMildPct,
      resumePct: config.batteryResumePct,
      highPowerOverride: config.batteryHighPowerOverride
    )
    let powerMonitor = PowerMonitor(config: powerConfig) {
      let snapshot = Battery.read()
      let onAC = snapshot.acState == "charging" || snapshot.acState == "ac_not_charging"
      return PowerMonitor.Reading(
        percent: snapshot.percent,
        isLowPowerModeEnabled: ProcessInfo.processInfo.isLowPowerModeEnabled,
        isOnACPower: onAC,
        isHighPowerMode: onAC ? Battery.highPowerModeActive() : false
      )
    }
    powerMonitor.setOnChange { level in
      let throttle: PowerThrottleLevel
      let haltReason: String
      switch level {
      case .none:
        throttle = .none
        haltReason = "battery"
      case .mild:
        throttle = .mild
        haltReason = "battery"
      case .hard:
        throttle = .hard
        haltReason =
          ProcessInfo.processInfo.isLowPowerModeEnabled
          ? "low_power_mode"
          : "battery"
      }
      Task { await router.applyPowerThrottle(throttle, haltReason: haltReason) }
    }
    powerMonitor.start()
    let powerStateObserver = NotificationCenter.default.addObserver(
      of: ProcessInfo.processInfo,
      for: .powerStateDidChange
    ) { (_: ProcessInfo.PowerStateDidChangeMessage) in
      powerMonitor.reevaluate()
    }
    _ = powerStateObserver

    // XPC control surface for first-party Swift clients (lmd CLI,
    // lmd-tui). Shares `state` with the HTTP routes so both transports
    // see the same router and catalog. The listener is retained for
    // the life of the process; let the constant pin it.
    let xpcListener: XPCListener?
    if config.disableXPC {
      xpcListener = nil
      log.info("xpc.disabled reason=environment")
    } else {
      do {
        xpcListener = try startXPCControl(state: state)
      } catch let skipped as XPCListenerSkippedError {
        xpcListener = nil
        log.notice("xpc.listener_skipped reason=\(skipped.reason, privacy: .public)")
      } catch {
        xpcListener = nil
        log.error("xpc.listener_failed reason=\(String(describing: error), privacy: .public)")
      }
    }
    _ = xpcListener

    // Host XPC surface for model host children (lmd-model-host). Children dial
    // in on io.goodkind.lmd.host and bind to the XPCModelServer the router
    // spawned. Distinct from the control listener above; retained for the life
    // of the process.
    let hostListener: XPCListener?
    if config.disableXPC {
      hostListener = nil
      log.info("host.disabled reason=environment")
    } else {
      do {
        hostListener = try startHostListener(pending: state.pendingSpawns)
      } catch let skipped as XPCListenerSkippedError {
        hostListener = nil
        log.notice("host.listener_skipped reason=\(skipped.reason, privacy: .public)")
      } catch {
        hostListener = nil
        log.error("host.listener_failed reason=\(String(describing: error), privacy: .public)")
      }
    }
    _ = hostListener

    // The router rechecks the last use and active requests before releasing weights.
    let idleMinutes = config.idleMinutes
    let chatIdleCutoff = TimeInterval(idleMinutes * 60)
    let embedIdleMinutes = config.embeddingIdleMinutes
    let embedIdleCutoff = TimeInterval(embedIdleMinutes * 60)
    Task {
      while !Task.isCancelled {
        try? await Task.sleep(nanoseconds: 60 * 1_000_000_000)
        let snap = await router.snapshot()
        let now = Date()
        for candidate in snap.loaded where candidate.isIdle && !candidate.loadConfig.isPinned {
          let cutoff = idleCutoff(
            for: candidate, defaultChat: chatIdleCutoff, defaultEmbedding: embedIdleCutoff)
          guard now.timeIntervalSince(candidate.lastUsed) >= cutoff else { continue }
          if await router.releaseIfIdle(modelID: candidate.modelID, lastUsed: candidate.lastUsed) {
            log.info("model.idle_release id=\(candidate.modelID, privacy: .public)")
          }
        }

        // Keep the reserve even when nothing has gone idle, so a slow rise in
        // memory use from other applications still triggers unloading.
        await router.enforceHeadroom()
      }
    }

    // Sensor sampler: replaces the standalone swiftmon daemon. Runs as
    // a background Task inside the broker and writes a JSONL record
    // every `LMD_SAMPLE_INTERVAL` seconds under `LMD_DATA_DIR`.
    let dataDir = config.dataDir
    let sampler = SensorSampler(
      config: .init(
        baseDir: dataDir,
        intervalSeconds: config.sampleInterval
      ))
    sampler.start()

    log.notice("fan_control.disabled reason=moratorium")

    // HTTP router
    let httpRouter = Router()
    registerRoutes(on: httpRouter, state: state)
    registerEngineRoutes(on: httpRouter, state: state, pressure: pressureMonitor)
    let stopObservers = state.engine.observeShutdown()
    defer { for observer in stopObservers { observer.cancel() } }

    slog("HTTP server starting on \(config.host):\(config.port)")

    let app = Application(
      router: httpRouter,
      server: transcriptionServer(),
      configuration: .init(
        address: .hostname(config.bindHost, port: config.port),
        serverName: "swiftlmd/\(SwiftLMCore.version)"
      )
    )
    do {
      try await app.runService()
    } catch {
      await state.mcp?.shutdown()
      throw error
    }
    await state.mcp?.shutdown()
  }
}

// MARK: - Orphan reaper

/// Kill model subprocesses left behind by a previous broker that died without
/// reaping its helpers. `SwiftLM` and `lmd-model-host` processes reparented to
/// launchd (ppid==1) are orphans that still hold GB. A live broker's own helpers
/// have that broker as their parent, so ppid==1 never matches them; an unrelated
/// broker's live helpers are safe for the same reason.
func reapOrphanedModelProcesses() {
  let listing = Process()
  listing.executableURL = URL(fileURLWithPath: "/bin/ps")
  listing.arguments = ["-axo", "pid=,ppid=,comm="]
  let pipe = Pipe()
  listing.standardOutput = pipe
  do {
    try listing.run()
  } catch {
    log.error("reaper.ps_failed err=\(String(describing: error), privacy: .public)")
    return
  }
  let data = pipe.fileHandleForReading.readDataToEndOfFile()
  listing.waitUntilExit()
  guard let text = String(data: data, encoding: .utf8) else {
    return
  }
  for rawLine in text.split(separator: "\n") {
    let fields = rawLine.split(separator: " ", omittingEmptySubsequences: true)
    guard fields.count >= 3, let pid = Int32(fields[0]), let ppid = Int32(fields[1]) else {
      continue
    }
    guard ppid == 1 else {
      continue
    }
    let comm = fields[2...].joined(separator: " ")
    let isModelProcess =
      comm.hasSuffix("/SwiftLM") || comm == "SwiftLM"
      || comm.hasSuffix("/lmd-model-host") || comm == "lmd-model-host"
    guard isModelProcess else {
      continue
    }
    kill(pid, SIGKILL)
    log.notice(
      "reaper.killed_orphan pid=\(pid, privacy: .public) comm=\(comm, privacy: .public)")
  }
}

// MARK: - Routes

func registerRoutes(on router: Router<BasicRequestContext>, state: BrokerState) {
  log.debug("broker.registering_routes")
  router.get("/health") { _, _ -> Response in
    let body = ByteBuffer(string: #"{"status":"ok","service":"swiftlmd"}"#)
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: body)
    )
  }

  router.get("/v1/models") { _, _ -> Response in
    let models = state.catalog.withLock { $0.refresh() }
    var entries = models.map { modelEntry($0, state: state) }
    for profile in try state.profiles.profiles() {
      guard state.aliasStore.resolve(profile.id) == nil,
        !models.contains(where: { ModelCatalog.matches($0, id: profile.id) }),
        let base = models.first(where: { ModelCatalog.matches($0, id: profile.modelID) }),
        base.kind == .chat
      else { continue }
      entries.append(modelEntry(base, state: state, profile: profile))
    }
    let response = OpenAIModelsResponse(object: "list", data: entries)
    let data = try JSONEncoder().encode(response)
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: data))
    )
  }

  router.get("/v1/models/**") { request, _ -> Response in
    let encodedID = String(request.uri.path.dropFirst("/v1/models/".count))
    guard let id = encodedID.removingPercentEncoding, !id.isEmpty else {
      return errorResponse(
        status: .badRequest, message: "Invalid model ID.", type: "invalid_request_error")
    }
    let profile = try state.profiles.resolve(id, lookup: state.resolve(id:))
    guard let descriptor = state.resolve(id: profile?.modelID ?? id),
      profile == nil || descriptor.kind == .chat
    else {
      return errorResponse(
        status: .notFound,
        message: "Unknown model \(id).",
        type: "invalid_request_error",
        code: "model_not_found"
      )
    }
    let data = try JSONEncoder().encode(modelEntry(descriptor, state: state, profile: profile))
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: data))
    )
  }

  router.get("/swiftlmd/loaded") { _, _ async throws -> Response in
    let snap = await state.router.snapshot()
    let reading = await state.router.memoryReading()
    let reserveBytes = await state.router.reserveBytes
    let encoder = JSONEncoder()
    encoder.dateEncodingStrategy = .iso8601
    let data = try encoder.encode(
      brokerLoadedSnapshot(
        state: state, snap: snap, reading: reading, reserveBytes: reserveBytes))
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: data))
    )
  }

  router.get("/swiftlmd/metrics") { _, _ async throws -> Response in
    let merged = await brokerMetricsSnapshot(state: state)
    let data = try MetricsJSON.encoder.encode(merged)
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: data))
    )
  }

  router.get("/swiftlmd/traces") { _, _ async throws -> Response in
    let merged = await brokerMetricsSnapshot(state: state)
    let data = try MetricsJSON.tracesPayload(from: merged)
    return Response(
      status: .ok,
      headers: [.contentType: "application/json"],
      body: .init(byteBuffer: ByteBuffer(data: data))
    )
  }

  if prometheusMetricsEnabled() {
    router.get("/metrics") { _, _ async -> Response in
      let merged = await brokerMetricsSnapshot(state: state)
      let body = PrometheusExposition.render(merged)
      return Response(
        status: .ok,
        headers: [.contentType: "text/plain; version=0.0.4"],
        body: .init(byteBuffer: ByteBuffer(string: body))
      )
    }
  }

  router.post("/api/v1/models/load") { req, _ async throws -> Response in
    let bodyBuffer = try await req.body.collect(upTo: 1_024 * 1_024)
    let bodyData = Data(buffer: bodyBuffer)
    let request: ModelLoadRequest
    do {
      request = try JSONDecoder().decode(ModelLoadRequest.self, from: bodyData)
    } catch {
      return errorResponse(
        status: .badRequest,
        message: "invalid load request",
        type: "invalid_request_error"
      )
    }
    do {
      let response = try await performModelLoad(state: state, request: request)
      let data = try JSONEncoder().encode(response)
      return Response(
        status: request.estimateOnly ? .ok : .accepted,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data))
      )
    } catch let error as BrokerError {
      let status: HTTPResponse.Status
      switch error.kind {
      case .modelNotFound:
        status = .notFound
      case .servicePaused:
        status = .serviceUnavailable
      default:
        status = .badRequest
      }
      return errorResponse(status: status, message: error.message, type: error.kind.rawValue)
    } catch {
      return errorResponse(
        status: .serviceUnavailable,
        message: "load failed: \(error)",
        type: "load_failed"
      )
    }
  }

  router.post("/api/v1/models/unload") { req, _ async throws -> Response in
    let bodyBuffer = try await req.body.collect(upTo: 1_024 * 1_024)
    let bodyData = Data(buffer: bodyBuffer)
    let request: ModelUnloadRequest
    do {
      request = try JSONDecoder().decode(ModelUnloadRequest.self, from: bodyData)
    } catch {
      return errorResponse(
        status: .badRequest,
        message: "invalid unload request",
        type: "invalid_request_error"
      )
    }
    do {
      let response = try await performModelUnload(state: state, request: request)
      let data = try JSONEncoder().encode(response)
      return Response(
        status: .ok,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data))
      )
    } catch let error as BrokerError {
      let status: HTTPResponse.Status = error.kind == .modelNotFound ? .notFound : .badRequest
      return errorResponse(status: status, message: error.message, type: error.kind.rawValue)
    }
  }

  registerTranscriptionRoutes(on: router)
  registerUsageRoutes(on: router, store: state.usage)
  registerPromptCacheRoutes(on: router, state: state)
  state.mcp?.register(on: router)

  router.post("/v1/embeddings") { req, _ async throws -> Response in
    try await handleEmbeddings(req: req, state: state)
  }

  router.postWithDisconnectMonitor("/v1/decisions") { req, _ in
    let arrival = RequestArrival()
    return try await req.body.consumeWithCancellationOnInboundClose { source in
      let buffer = try await source.collect(upTo: maximumChatRequestBytes)
      let request: OpenAIDecisions
      do {
        request = try OpenAIDecisions(Data(buffer: buffer))
      } catch {
        return renderBackendChatResult(OpenAIDecisions.invalid(error))
      }
      let result = try await routeChat(
        endpoint: .systemOne, req: req, state: state, data: request.systemBody, arrival: arrival)
      return renderBackendChatResult(request.response(result))
    }
  }
  router.postWithDisconnectMonitor("/v1/responses") { req, _ in
    let arrival = RequestArrival()
    return try await req.body.consumeWithCancellationOnInboundClose { source in
      let buffer = try await source.collect(upTo: maximumChatRequestBytes)
      let result = try await state.responses.serve(Data(buffer: buffer)) { body in
        try await routeChat(
          endpoint: .chatCompletions, req: req, state: state, data: body, arrival: arrival)
      }
      return renderBackendChatResult(result)
    }
  }
  router.get("/v1/responses/:id") { _, context async throws -> Response in
    let id = try context.parameters.require("id")
    return renderBackendChatResult(await state.responses.retrieve(id))
  }
  router.delete("/v1/responses/:id") { _, context async throws -> Response in
    let id = try context.parameters.require("id")
    return renderBackendChatResult(await state.responses.delete(id))
  }
  router.postWithDisconnectMonitor("/v1/messages") { req, _ in
    try await handleChat(endpoint: .chatCompletions, req: req, state: state, messagesAPI: true)
  }
  router.postWithDisconnectMonitor("/v1/messages/count_tokens") { req, _ in
    try await handleChat(endpoint: .countTokens, req: req, state: state, messagesAPI: true)
  }
  for endpoint in OpenAIChatEndpoint.allCases {
    router.postWithDisconnectMonitor(RouterPath(endpoint.path)) { req, _ in
      try await handleChat(endpoint: endpoint, req: req, state: state)
    }
  }
  for endpoint in [OpenAIChatEndpoint.tokenize, .detokenize] {
    router.postWithDisconnectMonitor(RouterPath("/v1" + endpoint.path)) { req, _ in
      try await handleChat(endpoint: endpoint, req: req, state: state)
    }
  }

  // GET /swiftlmd/events  Server-Sent-Events stream of broker lifecycle.
  //   Subscribers receive every future event plus the last 32 buffered
  //   events as backfill so a reconnecting TUI can catch up.
  router.get("/swiftlmd/events") { _, _ -> Response in
    let body = ResponseBody(asyncSequence: BrokerEventsSequence(backfillCount: 32))
    return Response(
      status: .ok,
      headers: [
        .contentType: "text/event-stream",
        .cacheControl: "no-cache",
      ],
      body: body
    )
  }

  // swiftlmd-specific control plane.
  //
  // POST /swiftlmd/preload  body {"model": "<id>"}
  //   Spawns the backend and warms it without sending a chat request.
  //   Returns 202 when ready.
  router.post("/swiftlmd/preload") { req, _ async throws -> Response in
    let bodyBuffer = try await req.body.collect(upTo: 1_024 * 1_024)
    let bodyData = Data(buffer: bodyBuffer)
    let request: ModelLoadRequest
    do {
      request = try JSONDecoder().decode(ModelLoadRequest.self, from: bodyData)
    } catch {
      return errorResponse(
        status: .badRequest, message: "missing `model`", type: "invalid_request_error")
    }
    do {
      let response = try await performModelLoad(state: state, request: request)
      let data = try JSONEncoder().encode(response)
      return Response(
        status: request.estimateOnly ? .ok : .accepted,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data))
      )
    } catch let error as BrokerError {
      let status: HTTPResponse.Status
      switch error.kind {
      case .modelNotFound:
        status = .notFound
      case .servicePaused:
        status = .serviceUnavailable
      default:
        status = .badRequest
      }
      return errorResponse(status: status, message: error.message, type: error.kind.rawValue)
    } catch {
      return errorResponse(
        status: .serviceUnavailable,
        message: "preload failed: \(error)",
        type: "preload_failed"
      )
    }
  }

  // POST /swiftlmd/unload  body {"model": "<id>"}
  //   Force-unloads a model even if it was loaded moments ago.
  router.post("/swiftlmd/unload") { req, _ async throws -> Response in
    let bodyBuffer = try await req.body.collect(upTo: 1_024 * 1_024)
    let bodyData = Data(buffer: bodyBuffer)
    let request: ModelUnloadRequest
    do {
      request = try JSONDecoder().decode(ModelUnloadRequest.self, from: bodyData)
    } catch {
      return errorResponse(
        status: .badRequest, message: "missing `model`", type: "invalid_request_error")
    }
    do {
      let response = try await performModelUnload(state: state, request: request)
      let data = try JSONEncoder().encode(response)
      return Response(
        status: .ok,
        headers: [.contentType: "application/json"],
        body: .init(byteBuffer: ByteBuffer(data: data))
      )
    } catch let error as BrokerError {
      let status: HTTPResponse.Status = error.kind == .modelNotFound ? .notFound : .badRequest
      return errorResponse(status: status, message: error.message, type: error.kind.rawValue)
    }
  }
}

// MARK: - Embeddings

private func invalidEmbeddingOptions(stream: Bool, format: String?) -> Response? {
  if stream {
    return errorResponse(
      status: .badRequest,
      message: "stream is not supported for embeddings",
      type: "invalid_request_error"
    )
  }
  if let fmt = format, fmt != "float" {
    return errorResponse(
      status: .badRequest,
      message: "only encoding_format float is supported",
      type: "invalid_request_error"
    )
  }
  return nil
}

func handleEmbeddings(req: Request, state: BrokerState) async throws -> Response {
  let bodyBuffer = try await req.body.collect(upTo: 32 * 1_024 * 1_024)
  let bodyData = Data(buffer: bodyBuffer)
  guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any],
    let modelField = json["model"] as? String
  else {
    return errorResponse(
      status: .badRequest, message: "missing `model` field", type: "invalid_request_error")
  }
  if let rejection = invalidEmbeddingOptions(
    stream: (json["stream"] as? Bool) == true,
    format: json["encoding_format"] as? String)
  {
    return rejection
  }

  let inputs: [String]
  if let s = json["input"] as? String {
    inputs = [s]
  } else if let arr = json["input"] as? [String] {
    inputs = arr
  } else {
    return errorResponse(
      status: .badRequest,
      message: "`input` must be a string or array of strings",
      type: "invalid_request_error"
    )
  }

  guard let descriptor = state.resolve(id: modelField) else {
    return errorResponse(
      status: .notFound,
      message: "unknown model \(modelField)",
      type: "model_not_found",
      code: "model_not_found"
    )
  }
  guard descriptor.kind == .embedding else {
    return errorResponse(
      status: .badRequest,
      message: "model is not an embedding model; use /v1/chat/completions",
      type: "invalid_request_error"
    )
  }

  let requestID = UUID()
  guard state.activity.begin(id: requestID, model: modelField, priority: "normal", maxTokens: nil)
  else {
    return errorResponse(
      status: .serviceUnavailable, message: "The broker is releasing weights.", type: "engine_busy")
  }
  var outcome = RequestActivity.Outcome.failed
  defer { state.activity.end(id: requestID, outcome: Task.isCancelled ? .cancelled : outcome) }
  let requestIDString = requestID.uuidString
  let receivedContext = TraceContext(
    modelID: descriptor.id,
    modelKind: .embedding,
    requestID: requestID
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestReceived.rawValue,
    context: receivedContext,
    snapshot: .current(),
    extras: ["transport": "http", "input_count": "\(inputs.count)"]
  )
  log.notice(
    "embedding.request_started request_id=\(requestIDString, privacy: .public) transport=http model=\(descriptor.id, privacy: .public) count=\(inputs.count, privacy: .public)"
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestStarted.rawValue,
    context: receivedContext,
    snapshot: .current(),
    extras: ["transport": "http", "input_count": "\(inputs.count)"]
  )

  let server: ModelServer
  do {
    server = try await state.router.routeEmbeddingAndBegin(descriptor)
  } catch let err as ModelRouter.RouteError {
    log.error(
      "embedding.request_failed request_id=\(requestIDString, privacy: .public) transport=http model=\(descriptor.id, privacy: .public) count=\(inputs.count, privacy: .public) stage=route err=\(String(describing: err), privacy: .public)"
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: receivedContext,
      snapshot: .current(),
      extras: [
        "transport": "http",
        "stage": "route",
        "error": String(describing: err),
      ]
    )
    let payload = embeddingRouteErrorPayload(err)
    let status: HTTPResponse.Status
    switch payload.statusCode {
    case httpStatusBadRequest:
      status = .badRequest
    case httpStatusConflict:
      status = .conflict
    case httpStatusTooManyRequests:
      status = .tooManyRequests
    default:
      status = .serviceUnavailable
    }
    return errorResponse(status: status, message: payload.message, type: payload.type)
  }

  state.activity.update(id: requestID, phase: "embedding")
  let routerInfo = await state.router.embeddingLoadInfo(modelID: descriptor.id)
  let routedContext = TraceContext(
    modelID: descriptor.id,
    modelKind: .embedding,
    loadID: routerInfo?.loadID,
    backendObjectID: routerInfo?.backendObjectID,
    requestID: requestID
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestRouted.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: ["transport": "http"]
  )
  let requestDoneToken = BackendLifetimeToken {
    await state.router.embeddingRequestDone(modelID: descriptor.id)
  }

  let embedResult: EmbeddingServerResult
  do {
    embedResult = try await embedWithModelServer(
      server: server,
      inputs: inputs,
      requestID: requestID
    )
  } catch {
    await requestDoneToken.finish()
    log.error(
      "embedding.request_failed request_id=\(requestIDString, privacy: .public) transport=http model=\(descriptor.id, privacy: .public) count=\(inputs.count, privacy: .public) stage=embed err=\(String(describing: error), privacy: .public)"
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: [
        "transport": "http",
        "stage": "embed",
        "error": String(describing: error),
      ]
    )
    return embeddingFailureResponse(error)
  }
  let vectors = embedResult.vectors
  // Battery throttle: pace before releasing the slot so consecutive embeds leave
  // a GPU-idle gap. The sleep runs in this handler task, not the router actor, so
  // chat and other routing are never blocked while a request is paced.
  let embeddingPacingNanos = await state.router.embeddingPacing()
  if embeddingPacingNanos > 0 {
    try? await Task.sleep(nanoseconds: embeddingPacingNanos)
  }
  await requestDoneToken.finish()
  BackendTrace.notice(
    phase: TracePhase.Broker.requestDoneAck.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: ["transport": "http", "vectors": "\(vectors.count)"]
  )
  log.notice(
    "embedding.request_completed request_id=\(requestIDString, privacy: .public) transport=http model=\(descriptor.id, privacy: .public) count=\(inputs.count, privacy: .public) vectors=\(vectors.count, privacy: .public)"
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestCompleted.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: ["transport": "http", "vectors": "\(vectors.count)"]
  )

  struct EmbRow: Codable {
    let object: String
    let embedding: [Float]
    let index: Int
  }
  struct EmbOut: Codable {
    let object: String
    let data: [EmbRow]
    let model: String
    // swift-format-ignore: AlwaysUseLowerCamelCase
    // Field names mirror the OpenAI embedding usage wire format verbatim.
    struct Usage: Codable {
      let prompt_tokens: Int
      let total_tokens: Int
    }
    let usage: Usage
  }
  let rows = vectors.enumerated().map { i, vec in
    EmbRow(object: "embedding", embedding: vec, index: i)
  }
  // Embeddings have no completion tokens, so total equals the real prompt count
  // the host tokenized and reported in its usage frame.
  let out = EmbOut(
    object: "list",
    data: rows,
    model: openAIModelId(descriptor),
    usage: .init(
      prompt_tokens: embedResult.promptTokens,
      total_tokens: embedResult.promptTokens
    )
  )
  let data = try JSONEncoder().encode(out)
  outcome = .completed
  BackendTrace.notice(
    phase: TracePhase.Broker.requestResponseSent.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: ["transport": "http", "bytes": "\(data.count)"]
  )
  return Response(
    status: .ok,
    headers: [.contentType: "application/json"],
    body: .init(byteBuffer: ByteBuffer(data: data))
  )
}

// MARK: - Chat ingress

private struct ChatProxyLogContext: Sendable {
  let requestID: UUID
  let clientRequestID: String?
  let startedAt: Date
  let endpointPath: String
  let wantsStream: Bool
  let requestBodyBytes: Int
  let modelID: String
  let modelPath: String

  var requestIDString: String {
    clientRequestID ?? requestID.uuidString
  }
}

private struct SafeErrorFields: Sendable {
  let type: String
  let message: String
}

private func safeErrorFields(_ error: Error) -> SafeErrorFields {
  if let urlError = error as? URLError {
    return SafeErrorFields(
      type: "URLError.\(urlError.code.rawValue)",
      message: urlError.localizedDescription
    )
  }
  return SafeErrorFields(
    type: String(reflecting: Swift.type(of: error)),
    message: String(describing: error)
  )
}

private func estimatedPromptCharacters(in value: Any) -> Int {
  switch value {
  case let string as String:
    return string.count
  case let array as [Any]:
    return array.reduce(0) { partial, item in
      partial + estimatedPromptCharacters(in: item)
    }
  case let dictionary as [String: Any]:
    if let type = dictionary["type"] as? String,
      type == "image_url" || type == "input_audio"
    {
      return 0
    }
    return dictionary.reduce(0) { partial, item in
      partial + estimatedPromptCharacters(in: item.value)
    }
  default:
    return 0
  }
}

private func estimatedPromptTokens(for request: PreparedChatRequest) -> Int {
  let characters: Int
  switch request.endpoint {
  case .chatCompletions:
    characters = estimatedPromptCharacters(in: request.json["messages"] ?? [])
  case .completions:
    characters = estimatedPromptCharacters(in: request.json["prompt"] ?? "")
  case .countTokens, .applyTemplate, .tokenize, .detokenize, .judgments, .rerank, .systemOne:
    return 0
  }
  return max(1, (characters / 4) + 32)
}

private func chatRequestBudgetError(
  prepared: PreparedChatRequest,
  loadConfig: ModelLoadConfig,
  promptCacheMaxTokens: Int?
) -> String? {
  let estimatedTokens = estimatedPromptTokens(for: prepared)
  if let contextLength = loadConfig.contextLength, estimatedTokens > contextLength {
    return "estimated prompt tokens \(estimatedTokens) exceed context_length \(contextLength)"
  }
  if let promptCacheLimit = promptCacheMaxTokens, estimatedTokens > promptCacheLimit {
    return
      "estimated prompt tokens \(estimatedTokens) exceed prompt cache limit \(promptCacheLimit)"
  }
  return nil
}

private func elapsedMilliseconds(since start: Date) -> Int {
  max(0, Int((Date().timeIntervalSince(start) * 1_000).rounded()))
}

private func lmReviewRequestID(from req: Request) -> String? {
  guard let fieldName = HTTPField.Name("X-LM-Review-Request-ID") else {
    return nil
  }
  guard let rawValue = req.headers[fieldName]?.trimmingCharacters(in: .whitespacesAndNewlines)
  else {
    return nil
  }
  guard !rawValue.isEmpty else {
    return nil
  }
  return String(rawValue.prefix(128))
}

private func chatTraceExtras(
  for context: ChatProxyLogContext,
  additional: [String: String] = [:]
) -> [String: String] {
  var extras = [
    "transport": "http",
    "endpoint": context.endpointPath,
    "stream": "\(context.wantsStream)",
    "request_bytes": "\(context.requestBodyBytes)",
    "model_path": context.modelPath,
    "client_request_id": context.clientRequestID ?? "none",
  ]
  for (key, value) in additional {
    extras[key] = value
  }
  return extras
}

private func logChatParseFailure(
  requestID: UUID,
  clientRequestID: String?,
  startedAt: Date,
  endpoint: OpenAIChatEndpoint,
  requestBodyBytes: Int,
  errorType: String,
  errorMessage: String
) {
  log.error(
    """
    chat.request_failed request_id=\(clientRequestID ?? requestID.uuidString, privacy: .public) \
    client_request_id=\(clientRequestID ?? "none", privacy: .public) \
    endpoint=\(endpoint.path, privacy: .public) stream=unknown model=unknown \
    model_path=unknown upstream_port=none upstream_path=\(endpoint.path, privacy: .public) \
    request_bytes=\(requestBodyBytes, privacy: .public) status_code=400 \
    duration_ms=\(elapsedMilliseconds(since: startedAt), privacy: .public) \
    stage=parse error_type=\(errorType, privacy: .public) error_message=\(errorMessage, privacy: .public)
    """
  )
}

private func logChatRequestReceived(_ context: ChatProxyLogContext) {
  log.notice(
    """
    chat.request_received request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    request_bytes=\(context.requestBodyBytes, privacy: .public)
    """
  )
}

private func logChatRequestStarted(_ context: ChatProxyLogContext) {
  log.notice(
    """
    chat.request_started request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    request_bytes=\(context.requestBodyBytes, privacy: .public)
    """
  )
}

private func logChatRequestRouted(
  _ context: ChatProxyLogContext,
  upstreamPort: Int?,
  upstreamPath: String
) {
  log.notice(
    """
    chat.request_routed request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    upstream_port=\(upstreamPort.map(String.init) ?? "none", privacy: .public) \
    upstream_path=\(upstreamPath, privacy: .public) \
    request_bytes=\(context.requestBodyBytes, privacy: .public)
    """
  )
}

private func logChatRequestDoneAck(
  _ context: ChatProxyLogContext,
  upstreamPort: Int?,
  upstreamPath: String
) {
  log.notice(
    """
    chat.request_done_ack request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    upstream_port=\(upstreamPort.map(String.init) ?? "none", privacy: .public) \
    upstream_path=\(upstreamPath, privacy: .public) \
    duration_ms=\(elapsedMilliseconds(since: context.startedAt), privacy: .public)
    """
  )
}

private func logChatRequestCompleted(
  _ context: ChatProxyLogContext,
  upstreamPort: Int?,
  upstreamPath: String,
  statusCode: Int,
  responseBodyBytes: Int?
) {
  let responseBytes = responseBodyBytes.map(String.init) ?? "stream"
  log.notice(
    """
    chat.request_completed request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    upstream_port=\(upstreamPort.map(String.init) ?? "none", privacy: .public) \
    upstream_path=\(upstreamPath, privacy: .public) \
    status_code=\(statusCode, privacy: .public) request_bytes=\(context.requestBodyBytes, privacy: .public) \
    response_bytes=\(responseBytes, privacy: .public) \
    duration_ms=\(elapsedMilliseconds(since: context.startedAt), privacy: .public)
    """
  )
}

private func logChatRequestFailed(
  _ context: ChatProxyLogContext,
  upstreamPort: Int?,
  upstreamPath: String,
  statusCode: Int?,
  stage: String,
  errorType: String,
  errorMessage: String
) {
  log.error(
    """
    chat.request_failed request_id=\(context.requestIDString, privacy: .public) \
    client_request_id=\(context.clientRequestID ?? "none", privacy: .public) \
    endpoint=\(context.endpointPath, privacy: .public) stream=\(context.wantsStream, privacy: .public) \
    model=\(context.modelID, privacy: .public) model_path=\(context.modelPath, privacy: .public) \
    upstream_port=\(upstreamPort.map(String.init) ?? "none", privacy: .public) \
    upstream_path=\(upstreamPath, privacy: .public) \
    status_code=\(statusCode.map(String.init) ?? "none", privacy: .public) \
    request_bytes=\(context.requestBodyBytes, privacy: .public) \
    duration_ms=\(elapsedMilliseconds(since: context.startedAt), privacy: .public) \
    stage=\(stage, privacy: .public) error_type=\(errorType, privacy: .public) \
    error_message=\(errorMessage, privacy: .public)
    """
  )
}

func handleChat(
  endpoint: OpenAIChatEndpoint,
  req: Request,
  state: BrokerState,
  messagesAPI: Bool = false
) async throws -> Response {
  let arrival = RequestArrival()
  let countOnly = endpoint == .countTokens
  return try await req.body.consumeWithCancellationOnInboundClose { source in
    let buffer = try await source.collect(upTo: maximumChatRequestBytes)
    var data = Data(buffer: buffer)
    var prepared: AnthropicMessages.Prepared?
    if messagesAPI {
      do {
        let request = try AnthropicMessages.prepare(data, countOnly: countOnly) {
          try ReasoningKeyStore.resolve()
        }
        prepared = request
        data = request.chatBody
      } catch {
        return renderBackendChatResult(
          AnthropicMessages.error(
            statusCode: httpStatusBadRequest, message: error.localizedDescription))
      }
    }
    let result: BackendChatResult
    let requestID = arrival.id
    do {
      result = try await routeChat(
        endpoint: endpoint, req: req, state: state, data: data, arrival: arrival)
    } catch {
      guard messagesAPI else { throw error }
      return renderBackendChatResult(
        AnthropicMessages.error(
          statusCode: httpBadGateway, message: "The model host failed to answer."))
    }
    if let prepared { return renderBackendChatResult(prepared.response(result)) }
    var response = renderBackendChatResult(result)
    if endpoint == .systemOne, let field = HTTPField.Name("x-typesafe-request-id") {
      response.headers[field] = requestID.uuidString
    }
    return response
  }
}

private func applyProfile(_ ingress: ParsedChatIngress, state: BrokerState) throws
  -> ParsedChatIngress
{
  guard let profile = try state.profiles.resolve(ingress.modelID, lookup: state.resolve(id:)) else {
    return ingress
  }
  return try ingress.applying(profile)
}

// MARK: - RequestArrival

private struct RequestArrival {
  let id = UUID()
  let startedAt = Date()
  let instant = ContinuousClock.now
}

private func routeChat(
  endpoint: OpenAIChatEndpoint,
  req: Request,
  state: BrokerState,
  data: Data,
  arrival: RequestArrival
) async throws -> BackendChatResult {
  let requestID = arrival.id
  let clientRequestID = lmReviewRequestID(from: req)
  let startedAt = arrival.startedAt
  let receivedAt = arrival.instant
  let bodyData = data

  let ingress: ParsedChatIngress
  do {
    ingress = try parseChatIngress(endpoint: endpoint, bodyData: bodyData)
  } catch {
    let message = (error as? ChatIngressError)?.description ?? "Invalid chat request."
    logChatParseFailure(
      requestID: requestID,
      clientRequestID: clientRequestID,
      startedAt: startedAt,
      endpoint: endpoint,
      requestBodyBytes: bodyData.count,
      errorType: "invalid_request_error",
      errorMessage: message
    )
    return backendErrorResult(
      statusCode: httpStatusBadRequest,
      message: message,
      type: "invalid_request_error"
    )
  }

  if state.engine.shuttingDown {
    return backendErrorResult(
      statusCode: httpUnavailable, message: "The broker is shutting down.", type: "server_shutdown")
  }
  do {
    let policy = try RequestPolicy(ingress, receivedAt: receivedAt)
    return try await policy.serve(id: requestID, model: ingress.modelID, activity: state.activity) {
      try await routeParsedChat(
        ingress,
        req: req,
        state: state,
        requestID: requestID,
        startedAt: startedAt)
    }
  } catch let invalid as RequestPolicy.Invalid {
    return RequestPolicy.rejection(invalid)
  }
}

private func routeParsedChat(
  _ original: ParsedChatIngress,
  req: Request,
  state: BrokerState,
  requestID: UUID,
  startedAt: Date
) async throws -> BackendChatResult {
  let ingress: ParsedChatIngress
  do {
    ingress = try await InlinePDF.expand(original) { input in
      state.activity.update(id: requestID, phase: "rendering")
      return try await PDFHost.shared.render(input)
    }
  } catch let error as MediaRecognition.Failure {
    return pdfError(error)
  }
  let endpoint = ingress.endpoint
  try Task.checkCancellation()
  let isOCR = ingress.modelID == VisionOCR.model
  let structured = ["response_format", "structured_outputs", "guided_grammar"]
    .contains { ingress.json[$0] != nil }
  if isOCR || ingress.mediaInspection.containsVideo, structured {
    return backendErrorResult(
      statusCode: httpStatusBadRequest,
      message: "The video and OCR hosts do not support structured output.",
      type: "invalid_request_error"
    )
  }
  if endpoint == .chatCompletions, isOCR {
    state.activity.update(id: requestID, phase: "ocr")
    return try await recognizeText(in: ingress)
  }

  state.activity.update(id: requestID, phase: "waiting_resources")
  let profiled = try applyProfile(ingress, state: state)
  let effective = try await state.mcp?.applying(to: profiled, request: req) ?? profiled
  let model = state.resolve(id: effective.modelID)
  let logContext = ChatProxyLogContext(
    requestID: requestID,
    clientRequestID: lmReviewRequestID(from: req),
    startedAt: startedAt,
    endpointPath: endpoint.path,
    wantsStream: ingress.wantsStream,
    requestBodyBytes: original.bodyData.count,
    modelID: model?.id ?? ingress.modelID,
    modelPath: model?.path ?? "unknown"
  )
  logChatRequestReceived(logContext)
  guard let descriptor = model else {
    return unknownChatModel(logContext)
  }
  let prepared = prepareChatRequest(
    ingress: effective, bodyData: effective.bodyData, json: effective.json, model: descriptor)
  let result = try await dispatchPreparedChat(prepared, state: state, logContext: logContext)
  let observed = await state.usage.observe(result, modelID: ingress.modelID)
  return canonicalizeBackendChatResult(observed, requestedModelID: ingress.modelID)
}

private func dispatchPreparedChat(
  _ prepared: PreparedChatRequest, state: BrokerState, logContext: ChatProxyLogContext
) async throws -> BackendChatResult {
  let receivedTraceContext = TraceContext(
    modelID: prepared.model.id,
    modelKind: .chat,
    requestID: logContext.requestID
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestReceived.rawValue,
    context: receivedTraceContext,
    snapshot: .current(),
    extras: chatTraceExtras(for: logContext)
  )

  let result: BackendChatResult
  switch dispatchChatRequest(prepared) {
  case .swiftLMProxy:
    result = try await xpcChatResult(request: prepared, state: state, logContext: logContext)
  case .videoBackend(let videoRequest):
    result = await dispatchVideo(videoRequest, state: state, logContext: logContext)
  case .failure(let failure):
    logChatRequestFailed(
      logContext,
      upstreamPort: nil,
      upstreamPath: prepared.endpoint.path,
      statusCode: httpStatusBadRequest,
      stage: "dispatch",
      errorType: "invalid_request_error",
      errorMessage: failure.description
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: receivedTraceContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "stage": "dispatch",
          "status_code": "400",
          "error_type": "invalid_request_error",
        ])
    )
    result = backendErrorResult(
      statusCode: httpStatusBadRequest,
      message: failure.description,
      type: "invalid_request_error"
    )
  }
  return result
}

private func unknownChatModel(_ context: ChatProxyLogContext) -> BackendChatResult {
  logChatRequestFailed(
    context,
    upstreamPort: nil,
    upstreamPath: context.endpointPath,
    statusCode: httpNotFound,
    stage: "resolve",
    errorType: "model_not_found",
    errorMessage: "model not found"
  )
  return backendErrorResult(
    statusCode: httpNotFound,
    message: "model not found: \(context.modelID). try GET /v1/models",
    type: "model_not_found",
    code: "model_not_found"
  )
}

private func dispatchVideo(
  _ videoRequest: VideoChatRouteRequest, state: BrokerState, logContext: ChatProxyLogContext
) async -> BackendChatResult {
  do {
    return try await xpcVideoChatResult(
      request: videoRequest,
      state: state,
      logContext: logContext
    )
  } catch let backendError as VideoChatBackendError {
    switch backendError {
    case .modelMissingVideoSamplingFPS:
      return backendErrorResult(
        statusCode: httpUnavailable,
        message: backendError.description,
        type: "model_missing_video_sampling_fps",
        code: "model_missing_video_sampling_fps"
      )
    case .notConfigured:
      return backendErrorResult(
        statusCode: httpUnavailable,
        message: backendError.description,
        type: "video_backend_failed"
      )
    }
  } catch let error as VideoChatRequestBuildError {
    return backendErrorResult(
      statusCode: httpStatusBadRequest,
      message: error.description,
      type: "invalid_request_error"
    )
  } catch {
    return backendErrorResult(
      statusCode: httpUnavailable,
      message: "video chat backend failed: \(error)",
      type: "video_backend_failed"
    )
  }
}

private func xpcVideoChatResult(
  request videoRequest: VideoChatRouteRequest,
  state: BrokerState,
  logContext: ChatProxyLogContext
) async throws -> BackendChatResult {
  let signpostState = signposter.beginInterval(
    "video.xpc",
    id: signposter.makeSignpostID(),
    "request_id=\(logContext.requestIDString, privacy: .public) model=\(logContext.modelID, privacy: .public)"
  )
  defer { signposter.endInterval("video.xpc", signpostState) }
  let receivedContext = TraceContext(
    modelID: videoRequest.model.id,
    modelKind: .video,
    requestID: logContext.requestID
  )
  logChatRequestStarted(logContext)
  BackendTrace.notice(
    phase: TracePhase.Broker.requestStarted.rawValue,
    context: receivedContext,
    snapshot: .current(),
    extras: chatTraceExtras(for: logContext)
  )

  let server: ModelServer
  do {
    server = try await state.router.routeVideoAndBegin(
      videoRequest.model,
      requestID: logContext.requestID
    )
  } catch let err as ModelRouter.RouteError {
    return videoRouteErrorResult(
      error: err,
      request: videoRequest,
      logContext: logContext,
      traceContext: receivedContext
    )
  }

  let routerInfo = await state.router.videoLoadInfo(modelID: videoRequest.model.id)
  let routedContext = TraceContext(
    modelID: videoRequest.model.id,
    modelKind: .video,
    loadID: routerInfo?.loadID,
    backendObjectID: routerInfo?.backendObjectID,
    requestID: logContext.requestID
  )
  let requestDoneToken = BackendLifetimeToken {
    await state.router.videoRequestDone(
      modelID: videoRequest.model.id,
      requestID: logContext.requestID
    )
    logChatRequestDoneAck(logContext, upstreamPort: nil, upstreamPath: videoRequest.endpoint.path)
    BackendTrace.notice(
      phase: TracePhase.Broker.requestDoneAck.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": "none",
          "upstream_path": videoRequest.endpoint.path,
        ])
    )
  }
  logChatRequestRouted(logContext, upstreamPort: nil, upstreamPath: videoRequest.endpoint.path)
  BackendTrace.notice(
    phase: TracePhase.Broker.requestRouted.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: chatTraceExtras(
      for: logContext,
      additional: [
        "upstream_port": "none",
        "upstream_path": videoRequest.endpoint.path,
      ])
  )

  do {
    let result = try await completeVideoChatWithModelServer(
      server: server,
      request: videoRequest,
      requestID: logContext.requestID
    )
    return await chatResultWithLifecycle(
      result,
      requestDoneToken: requestDoneToken,
      logContext: logContext,
      routedContext: routedContext,
      upstreamPort: nil,
      upstreamPath: videoRequest.endpoint.path
    )
  } catch {
    await requestDoneToken.finish()
    let fields = safeErrorFields(error)
    logChatRequestFailed(
      logContext,
      upstreamPort: nil,
      upstreamPath: videoRequest.endpoint.path,
      statusCode: nil,
      stage: "upstream",
      errorType: fields.type,
      errorMessage: fields.message
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": "none",
          "upstream_path": videoRequest.endpoint.path,
          "stage": "upstream",
          "error_type": fields.type,
        ])
    )
    throw error
  }
}

private func videoRouteErrorResult(
  error: ModelRouter.RouteError,
  request: VideoChatRouteRequest,
  logContext: ChatProxyLogContext,
  traceContext: TraceContext
) -> BackendChatResult {
  let payload = videoRouteErrorPayload(error)
  logChatRequestFailed(
    logContext,
    upstreamPort: nil,
    upstreamPath: request.endpoint.path,
    statusCode: payload.statusCode,
    stage: "route",
    errorType: payload.type,
    errorMessage: payload.message
  )
  BackendTrace.notice(
    phase: TracePhase.Broker.requestFailed.rawValue,
    context: traceContext,
    snapshot: .current(),
    extras: chatTraceExtras(
      for: logContext,
      additional: [
        "stage": "route",
        "status_code": "\(payload.statusCode)",
        "error_type": payload.type,
      ])
  )
  return backendErrorResult(
    statusCode: payload.statusCode,
    message: payload.message,
    type: payload.type
  )
}

private func xpcChatResult(
  request prepared: PreparedChatRequest,
  state: BrokerState,
  logContext: ChatProxyLogContext
) async throws -> BackendChatResult {
  let signpostState = signposter.beginInterval(
    "chat.xpc",
    id: signposter.makeSignpostID(),
    "request_id=\(logContext.requestIDString, privacy: .public) model=\(logContext.modelID, privacy: .public)"
  )
  defer { signposter.endInterval("chat.xpc", signpostState) }
  let receivedContext = TraceContext(
    modelID: prepared.model.id,
    modelKind: .chat,
    requestID: logContext.requestID
  )
  logChatRequestStarted(logContext)
  BackendTrace.notice(
    phase: TracePhase.Broker.requestStarted.rawValue,
    context: receivedContext,
    snapshot: .current(),
    extras: chatTraceExtras(for: logContext)
  )

  let server: ModelServer
  do {
    server = try await state.router.routeAndBegin(
      prepared.model,
      requestID: logContext.requestID
    )
  } catch let err as ModelRouter.RouteError {
    let payload = chatRouteErrorPayload(err, modelDisplayName: prepared.model.displayName)
    let result = backendErrorResult(
      statusCode: payload.statusCode,
      message: payload.message,
      type: payload.type
    )
    logChatRequestFailed(
      logContext,
      upstreamPort: nil,
      upstreamPath: prepared.endpoint.path,
      statusCode: payload.statusCode,
      stage: "route",
      errorType: payload.type,
      errorMessage: "\(payload.message): \(err)"
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: receivedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "stage": "route",
          "status_code": "\(payload.statusCode)",
          "error_type": payload.type,
        ])
    )
    return result
  }

  let routerInfo = await state.router.chatLoadInfo(modelID: prepared.model.id)
  let routedContext = TraceContext(
    modelID: prepared.model.id,
    modelKind: .chat,
    loadID: routerInfo?.loadID,
    backendObjectID: routerInfo?.backendObjectID,
    requestID: logContext.requestID
  )
  let requestDoneToken = BackendLifetimeToken {
    await state.router.requestDone(modelID: prepared.model.id, requestID: logContext.requestID)
    logChatRequestDoneAck(
      logContext, upstreamPort: nil, upstreamPath: prepared.endpoint.path)
    BackendTrace.notice(
      phase: TracePhase.Broker.requestDoneAck.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": "none",
          "upstream_path": prepared.endpoint.path,
        ])
    )
  }
  let loadedInfo = await state.router.loadedModelInfos().first {
    $0.modelID == prepared.model.id && $0.kind == .chat
  }
  let effectiveLoadConfig = loadedInfo?.loadConfig ?? .default
  if let budgetError = chatRequestBudgetError(
    prepared: prepared,
    loadConfig: effectiveLoadConfig,
    promptCacheMaxTokens: state.config.effectivePromptCacheMaxTokens
  ) {
    await requestDoneToken.finish()
    logChatRequestFailed(
      logContext,
      upstreamPort: nil,
      upstreamPath: prepared.endpoint.path,
      statusCode: 413,
      stage: "budget",
      errorType: "context_length_exceeded",
      errorMessage: budgetError
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": "none",
          "upstream_path": prepared.endpoint.path,
          "stage": "budget",
          "status_code": "413",
          "error_type": "context_length_exceeded",
        ])
    )
    return backendErrorResult(
      statusCode: 413,
      message: budgetError,
      type: "context_length_exceeded"
    )
  }
  logChatRequestRouted(logContext, upstreamPort: nil, upstreamPath: prepared.endpoint.path)
  BackendTrace.notice(
    phase: TracePhase.Broker.requestRouted.rawValue,
    context: routedContext,
    snapshot: .current(),
    extras: chatTraceExtras(
      for: logContext,
      additional: [
        "upstream_port": "none",
        "upstream_path": prepared.endpoint.path,
      ])
  )

  do {
    state.activity.update(id: logContext.requestID, phase: "prefill")
    let result = try await completeChatWithModelServer(
      server: server,
      request: prepared,
      requestID: logContext.requestID,
      headers: chatUpstreamHeaders(for: logContext, wantsStream: prepared.wantsStream)
    )
    return await chatResultWithLifecycle(
      result,
      requestDoneToken: requestDoneToken,
      logContext: logContext,
      routedContext: routedContext,
      upstreamPort: nil,
      upstreamPath: prepared.endpoint.path
    )
  } catch {
    await requestDoneToken.finish()
    let fields = safeErrorFields(error)
    logChatRequestFailed(
      logContext,
      upstreamPort: nil,
      upstreamPath: prepared.endpoint.path,
      statusCode: nil,
      stage: "upstream",
      errorType: fields.type,
      errorMessage: fields.message
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestFailed.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": "none",
          "upstream_path": prepared.endpoint.path,
          "stage": "upstream",
          "error_type": fields.type,
        ])
    )
    throw error
  }
}

private func chatUpstreamHeaders(
  for context: ChatProxyLogContext,
  wantsStream: Bool
) -> [String: String] {
  var headers = [
    "Content-Type": "application/json",
    "X-LMD-Request-ID": context.requestID.uuidString,
  ]
  if let clientRequestID = context.clientRequestID {
    headers["X-LM-Review-Request-ID"] = clientRequestID
  }
  if wantsStream {
    headers["Accept"] = "text/event-stream"
  }
  return headers
}

private func chatResultWithLifecycle(
  _ result: BackendChatResult,
  requestDoneToken lifetimeToken: BackendLifetimeToken,
  logContext: ChatProxyLogContext,
  routedContext: TraceContext,
  upstreamPort: Int?,
  upstreamPath: String
) async -> BackendChatResult {
  let upstreamPortField = upstreamPort.map(String.init) ?? "none"
  switch result {
  case .buffered(let statusCode, let contentType, let body):
    await lifetimeToken.finish()
    logChatRequestCompleted(
      logContext,
      upstreamPort: upstreamPort,
      upstreamPath: upstreamPath,
      statusCode: statusCode,
      responseBodyBytes: body.count
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestCompleted.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": upstreamPortField,
          "upstream_path": upstreamPath,
          "status_code": "\(statusCode)",
          "response_bytes": "\(body.count)",
        ])
    )
    BackendTrace.notice(
      phase: TracePhase.Broker.requestResponseSent.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": upstreamPortField,
          "upstream_path": upstreamPath,
          "status_code": "\(statusCode)",
          "response_bytes": "\(body.count)",
        ])
    )
    return .buffered(statusCode: statusCode, contentType: contentType, body: body)
  case .streaming(
    let statusCode, let contentType, let events, let appendDoneFrame, _):
    BackendTrace.notice(
      phase: TracePhase.Broker.requestResponseSent.rawValue,
      context: routedContext,
      snapshot: .current(),
      extras: chatTraceExtras(
        for: logContext,
        additional: [
          "upstream_port": upstreamPortField,
          "upstream_path": upstreamPath,
          "status_code": "\(statusCode)",
          "content_type": contentType,
        ])
    )
    let observedEvents = observedChatStream(
      events: events,
      lifetimeToken: lifetimeToken,
      onCompleted: {
        logChatRequestCompleted(
          logContext,
          upstreamPort: upstreamPort,
          upstreamPath: upstreamPath,
          statusCode: statusCode,
          responseBodyBytes: nil
        )
        BackendTrace.notice(
          phase: TracePhase.Broker.requestCompleted.rawValue,
          context: routedContext,
          snapshot: .current(),
          extras: chatTraceExtras(
            for: logContext,
            additional: [
              "upstream_port": upstreamPortField,
              "upstream_path": upstreamPath,
              "status_code": "\(statusCode)",
            ])
        )
      },
      onFailed: { error in
        let fields = safeErrorFields(error)
        logChatRequestFailed(
          logContext,
          upstreamPort: upstreamPort,
          upstreamPath: upstreamPath,
          statusCode: statusCode,
          stage: "stream",
          errorType: fields.type,
          errorMessage: fields.message
        )
        BackendTrace.notice(
          phase: TracePhase.Broker.requestFailed.rawValue,
          context: routedContext,
          snapshot: .current(),
          extras: chatTraceExtras(
            for: logContext,
            additional: [
              "upstream_port": upstreamPortField,
              "upstream_path": upstreamPath,
              "status_code": "\(statusCode)",
              "stage": "stream",
              "error_type": fields.type,
            ])
        )
      }
    )
    return .streaming(
      statusCode: statusCode,
      contentType: contentType,
      events: observedEvents,
      appendDoneFrame: appendDoneFrame,
      lifetimeToken: lifetimeToken
    )
  }
}

private func observedChatStream(
  events: AsyncThrowingStream<BackendStreamEvent, Error>,
  lifetimeToken: BackendLifetimeToken,
  onCompleted: @escaping @Sendable () async -> Void = {},
  onFailed: @escaping @Sendable (Error) async -> Void = { _ in }
) -> AsyncThrowingStream<BackendStreamEvent, Error> {
  AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
    let task = Task {
      do {
        for try await event in events {
          try Task.checkCancellation()
          continuation.yield(event)
        }
        await lifetimeToken.finish()
        await onCompleted()
        continuation.finish()
      } catch {
        await lifetimeToken.finish()
        await onFailed(error)
        continuation.finish(throwing: error)
      }
    }
    continuation.onTermination = { @Sendable _ in
      task.cancel()
      Task {
        await lifetimeToken.finish()
      }
    }
  }
}

// MARK: - Helpers

func errorResponse(
  status: HTTPResponse.Status,
  message: String,
  type: String,
  code: String? = nil
) -> Response {
  let env = ErrorEnvelope(
    error: .init(message: message, type: type, code: code)
  )
  let data = (try? JSONEncoder().encode(env)) ?? Data()
  return Response(
    status: status,
    headers: [.contentType: "application/json"],
    body: .init(byteBuffer: ByteBuffer(data: data))
  )
}

// MARK: - embeddingFailureResponse

/// Map an embedding failure to its HTTP response. An over-length input is a
/// client error, so it matches OpenAI with a 400 and the `context_length_exceeded`
/// code; every other failure stays a 503.
func embeddingFailureResponse(_ error: Error) -> Response {
  if case ModelServerEmbeddingError.contextLengthExceeded(let message) = error {
    return errorResponse(
      status: .badRequest,
      message: EmbeddingErrorEnvelope.clientMessage(message),
      type: "invalid_request_error",
      code: EmbeddingErrorEnvelope.contextLengthCode
    )
  }
  return errorResponse(
    status: .serviceUnavailable,
    message: "embedding failed: \(error)",
    type: "embedding_failed"
  )
}
