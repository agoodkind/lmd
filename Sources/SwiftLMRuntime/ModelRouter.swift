//
//  ModelRouter.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMTrace
import os

private let log = AppLogger.logger(category: "ModelRouter")

private typealias RouteKind = SwiftLMTrace.BackendKind
private typealias WireThrottleLevel = SwiftLMHostProtocol.ThrottleLevel

// MARK: - Spawner

public typealias ModelServerSpawner =
  @Sendable (
    _ model: ModelDescriptor,
    _ kind: SwiftLMTrace.BackendKind,
    _ loadConfig: ModelLoadConfig
  ) async throws -> ModelServer

// MARK: - Router state

private struct LoadedEntry: Sendable {
  let server: ModelServer
  let kind: RouteKind
  let loadID: UUID
  let backendObjectID: String
  let loadConfig: ModelLoadConfig
  let checkpointRevision: String?
  var lastUsed: Date
  var inFlight: Int

  init(
    server: ModelServer,
    kind: RouteKind,
    loadID: UUID = UUID(),
    loadConfig: ModelLoadConfig,
    checkpointRevision: String?
  ) {
    self.server = server
    self.kind = kind
    self.loadID = loadID
    self.backendObjectID = TraceContext.backendObjectID(of: server)
    self.loadConfig = loadConfig
    self.checkpointRevision = checkpointRevision
    self.lastUsed = Date()
    self.inFlight = 0
  }
}

private final class LoadingEntry: Sendable {
  let id: UUID
  let kind: RouteKind
  /// Bytes this in-flight load will occupy, reserved against concurrent
  /// admissions so two loads cannot both pass against the same free memory.
  let needingBytes: Int64
  let task: Task<ModelServer, Error>

  let config: ModelLoadConfig
  let checkpointRevision: String?

  init(
    kind: RouteKind,
    needingBytes: Int64,
    config: ModelLoadConfig,
    checkpointRevision: String?,
    task: Task<ModelServer, Error>
  ) {
    self.config = config
    self.checkpointRevision = checkpointRevision
    self.id = UUID()
    self.kind = kind
    self.needingBytes = needingBytes
    self.task = task
  }
}

private enum RouteState: Sendable {
  case loading(LoadingEntry)
  case loaded(LoadedEntry)
}

// MARK: - RoutedServer

/// A routed model server plus its trace identity, returned by the admission helpers.
private struct RoutedServer {
  let server: ModelServer
  let loadID: UUID?
  let backendObj: String?
}

// MARK: - LoadedDecision

/// The outcome of trying to admit a request to an already-loaded model.
private enum LoadedDecision {
  /// The current entry was torn down; load a fresh one.
  case reload
  /// A concurrency slot wait completed; re-evaluate from the top.
  case retry
  case served(RoutedServer)
}

// MARK: - QueueDeadline

private final class QueueDeadline {
  let expires: ContinuousClock.Instant
  var firstWait: ContinuousClock.Instant?

  init(expires: ContinuousClock.Instant) {
    self.expires = expires
  }
}

// MARK: - WaitOutcome

private enum WaitOutcome: Sendable, Equatable {
  case drained
  case powerPaused(reason: String)
  case queueFull
  case retry
  case timedOut
}

/// A request parked until it can proceed, either waiting for a concurrency slot
/// on a specific model or for memory to admit a load. Lives only in
/// `ModelRouter`'s actor-isolated state. Resumed with a typed outcome so the
/// caller can distinguish a normal retry from timeout, teardown, or a power-stop
/// cancellation. Load priority orders memory retries. Request priority orders model slots.
private final class ConcurrencyWaiter {
  let id: UUID
  let deadline: QueueDeadline
  var canRetryAdmission = false
  let priority: Int
  let continuation: CheckedContinuation<WaitOutcome, Never>
  let requestPriority = RequestPriority.current
  let since: ContinuousClock.Instant

  init(
    id: UUID,
    deadline: QueueDeadline,
    priority: Int,
    since: ContinuousClock.Instant,
    continuation: CheckedContinuation<WaitOutcome, Never>
  ) {
    self.since = since
    self.deadline = deadline
    self.id = id
    self.priority = priority
    self.continuation = continuation
  }
}

private enum UnloadDisposition {
  case evicted
  /// Reclaimed to make room for a strictly higher-priority load.
  case preempted
  case released
  case unloaded
}

public enum RouterLifecycleEvent: Sendable, Equatable {
  case modelSpawned(modelID: String, kind: SwiftLMTrace.BackendKind)
  case modelUnloaded(modelID: String, kind: SwiftLMTrace.BackendKind)
  case modelEvicted(modelID: String, kind: SwiftLMTrace.BackendKind)
  case modelPreempted(modelID: String, kind: SwiftLMTrace.BackendKind)
  case modelReleased(modelID: String, kind: SwiftLMTrace.BackendKind)
  case modelLoadCancelled(modelID: String, kind: SwiftLMTrace.BackendKind, loadID: String)
  case backendLaunchFailed(
    modelID: String,
    kind: SwiftLMTrace.BackendKind,
    errorDescription: String
  )
}

// MARK: - ModelRouter

/// Tracks loaded model servers and routes every backend kind through the same
/// lifecycle, admission, concurrency, eviction, and idle-unload path.
public actor ModelRouter {
  /// Bytes of system memory the router keeps free at all times. A load is
  /// admitted only when at least this much remains available afterward.
  public let reserveBytes: Int64
  /// Reads live system memory on demand. Injected so admission stays pure and
  /// testable.
  public let memoryProbe: MemoryProbe
  /// The router checks for reclaimed memory after each eviction.
  public let settleAttempts: Int
  public let settleIntervalNanos: UInt64
  /// How long a just-preempted model is refused a contended reload, so the
  /// client that kept it hot backs off instead of immediately re-contending.
  public let preemptCooldownNanos: UInt64
  public let spawner: ModelServerSpawner
  private let automaticChatEstimate: (@Sendable (ModelDescriptor) throws -> ChatMemoryEstimate?)?
  private let embeddingEstimate:
    (@Sendable (ModelDescriptor, ModelLoadConfig) throws -> ChatMemoryEstimate?)?

  /// Nanoseconds per millisecond, for converting the injected millisecond knobs.
  private static let nanosecondsPerMillisecond: UInt64 = 1_000_000
  /// Reserved waiter key for memory-admission waiters, distinct from any model id.
  private static let admissionWaiterKey = "\u{0}admission"
  /// Most admission waiters parked at once before new ones are refused immediately.
  private let maxAdmissionWaiters: Int
  public let chatMaxConcurrency: Int?
  /// The live embedding concurrency cap. Lowered by the battery throttle and
  /// restored to `configuredEmbeddingMaxConcurrency` when it releases.
  public private(set) var embeddingMaxConcurrency: Int?
  /// The configured embedding concurrency ceiling, never exceeded by the
  /// throttle and used as the restore target.
  private let configuredEmbeddingMaxConcurrency: Int?
  /// Inter-request embedding pacing in nanoseconds, set by the battery throttle.
  /// Read by the embeddings handler, which paces a request before releasing its
  /// slot so consecutive embeds leave a GPU-idle gap.
  private var embeddingPacingNanos: UInt64 = 0
  /// The active battery throttle level, applied to embedding servers as they
  /// load so a model spawned while throttled inherits the shrunken GPU cache.
  private var currentThrottleLevel: PowerThrottleLevel = .none
  /// True while the battery throttle is at `hard`, the stop level. New chat and
  /// embedding requests are refused with `RouteError.powerPaused`; in-flight
  /// requests already past the admission guard finish normally.
  private var powerHalted = false
  private var lastHalt: (id: UUID, reason: String)?
  private var powerHaltReason: String? { powerHalted ? lastHalt?.reason : nil }

  public let eventSink: @Sendable (RouterLifecycleEvent) -> Void

  private var routes: [String: RouteState] = [:]
  private var transcriptionBytes: Int64 = 0

  private struct ReleasedModel {
    let kind: RouteKind
    let config: ModelLoadConfig
    let loadID: UUID
  }

  private var releasedModels: [String: ReleasedModel] = [:]
  private var restoreCount = 0
  private var restoreFailures = 0
  // Include suspended admissions between a wakeup and the next actor turn.
  private var pendingRoutes: [String: Int] = [:]

  private struct LoadSample {
    let weightBytes: Int64
    let checkpointRevision: String?
    let chat: ChatLoadOptions?
    let contextLength: Int?
    let peakBytes: Int64
  }

  private var lastChatLoads: [String: LoadSample] = [:]

  /// Each model has an independent priority queue. Ties preserve arrival order.
  private var concurrencyWaiters: [String: [ConcurrencyWaiter]] = [:]
  private var admissionTurn: QueueDeadline?

  /// Concurrent admissions may need the same victim. Only the last owner can
  /// reopen its route when an admission stops waiting for memory.
  private var draining: [String: [UUID: OSAllocatedUnfairLock<Bool>]] = [:]

  private func isDraining(_ modelID: String) -> Bool {
    draining[modelID]?.values.contains { active in active.withLock { $0 } } == true
  }

  /// When each model was last preempted, used to gate contended reloads during
  /// the cooldown window.
  private var preemptedAt: [String: ContinuousClock.Instant] = [:]

  /// The whole-request wait budget: how long a request may park for memory or a
  /// concurrency slot before the router gives up. Set from `init` and settable
  /// for tests.
  private var queueTimeoutNanos: UInt64
  private var waitClock = WaitClock()
  private let priorityClock: @Sendable () -> ContinuousClock.Instant

  @preconcurrency
  public init(
    reserveBytes: Int64,
    memoryProbe: @escaping MemoryProbe,
    automaticChatEstimate: (@Sendable (ModelDescriptor) throws -> ChatMemoryEstimate?)? = nil,
    embeddingEstimate: (
      @Sendable (ModelDescriptor, ModelLoadConfig) throws -> ChatMemoryEstimate?
    )? = nil,
    spawner: @escaping ModelServerSpawner,
    chatMaxConcurrency: Int? = nil,
    embeddingMaxConcurrency: Int? = nil,
    settleAttempts: Int = 6,
    settleIntervalMillis: UInt64 = 250,
    preemptCooldownMillis: UInt64 = 5_000,
    requestWaitTimeoutMillis: UInt64 = 120_000,
    maxAdmissionWaiters: Int = 256,
    eventSink: @escaping @Sendable (RouterLifecycleEvent) -> Void = { _ in () },
    priorityClock: @escaping @Sendable () -> ContinuousClock.Instant = { .now }
  ) {
    self.reserveBytes = max(0, reserveBytes)
    self.memoryProbe = memoryProbe
    self.automaticChatEstimate = automaticChatEstimate
    self.embeddingEstimate = embeddingEstimate
    self.settleAttempts = max(1, settleAttempts)
    self.settleIntervalNanos = settleIntervalMillis * Self.nanosecondsPerMillisecond
    self.preemptCooldownNanos = preemptCooldownMillis * Self.nanosecondsPerMillisecond
    self.queueTimeoutNanos = requestWaitTimeoutMillis * Self.nanosecondsPerMillisecond
    self.maxAdmissionWaiters = maxAdmissionWaiters
    self.priorityClock = priorityClock
    self.spawner = spawner
    self.chatMaxConcurrency = positiveLimit(chatMaxConcurrency)
    let normalizedEmbeddingLimit = positiveLimit(embeddingMaxConcurrency)
    self.embeddingMaxConcurrency = normalizedEmbeddingLimit
    self.configuredEmbeddingMaxConcurrency = normalizedEmbeddingLimit
    self.eventSink = eventSink
  }

  // MARK: - Snapshot

  public struct Snapshot: Sendable {
    public let loaded: [EvictionCandidate]
    public let allocatedBytes: Int64
  }

  /// Dry check used by the estimate path. Reports whether a load could be
  /// admitted, either because memory is already safe or because unloading idle
  /// models would restore the reserve. Has no side effects.
  public func canLoad(needing newBytes: Int64, requestorPriority: Int = .max) -> Bool {
    let reading = memoryProbe()
    let deficit = headroomDeficit(reading: reading, needing: newBytes)
    if deficit == 0 {
      return true
    }
    let snap = snapshot()
    let plan = EvictionPolicy.planEvictionToFree(
      candidates: snap.loaded, bytesToFree: deficit, requestorPriority: requestorPriority)
    if plan.isEmpty {
      return false
    }
    let freed = projectedFreedBytes(plan: plan.all, in: snap)
    return reading.availableBytes - reservedLoadingBytes() + freed - newBytes >= reserveBytes
  }

  /// Current live memory reading. Used by the broker for status reporting.
  public func memoryReading() -> MemoryReading {
    memoryProbe()
  }

  // MARK: - Headroom enforcement

  /// Reserve memory until the recording host exits, including cancellation and failure.
  @preconcurrency
  public func withTranscriptionReservation<Result: Sendable>(
    modelID: String,
    bytes: Int64,
    operation: @Sendable () async throws -> Result
  ) async throws -> Result {
    try Task.checkCancellation()
    guard !powerHalted else { throw RouteError.powerPaused(reason: powerHaltReason ?? "battery") }
    let reading = memoryProbe()
    guard bytes > 0, !reading.underPressure, bytes <= reading.availableBytes,
      headroomDeficit(reading: reading, needing: bytes) == 0
    else {
      throw RouteError.insufficientHeadroom(
        modelID: modelID, needing: bytes, availableBytes: reading.availableBytes)
    }
    transcriptionBytes += bytes
    defer {
      transcriptionBytes -= bytes
      wakeAdmissionWaiters()
    }
    return try await operation()
  }

  /// Include temporary recording hosts in the cost of concurrent admissions.
  private func reservedLoadingBytes() -> Int64 {
    var total = Int128(transcriptionBytes)
    for state in routes.values {
      if case .loading(let loading) = state {
        total += Int128(loading.needingBytes)
      }
    }
    return Int64(clamping: total)
  }

  private func reservedEmbeddingBytes() -> Int64 {
    var total: Int128 = 0
    for state in routes.values {
      guard case .loaded(let entry) = state, entry.kind == .embedding,
        let estimate = entry.loadConfig.memoryEstimate
      else { continue }
      // The live sample already accounts for the resident part of this reservation.
      let resident = entry.server.reportedMemory?.footprintBytes ?? 0
      total += Int128(max(0, estimate.totalBytes - resident))
    }
    return Int64(clamping: total)
  }

  /// Headroom deficit for `needing` bytes after subtracting memory already
  /// reserved by in-flight loads.
  private func headroomDeficit(reading: MemoryReading, needing: Int64) -> Int64 {
    HeadroomPolicy.bytesToFree(
      availableBytes: Int64(
        clamping: Int128(reading.availableBytes)
          - Int128(reservedLoadingBytes()) - Int128(reservedEmbeddingBytes())),
      needing: needing,
      reserveBytes: reserveBytes)
  }

  public func embeddingMemoryEstimate(for model: ModelDescriptor, config: ModelLoadConfig) throws
    -> ChatMemoryEstimate?
  {
    try embeddingEstimate?(model, config)
  }

  /// Reclaim room for a load requested at `requestorPriority`: unload idle
  /// victims, drain-and-preempt busy lower-priority victims, then re-measure to
  /// confirm. Throws ``RouteError/insufficientHeadroom`` when the reserve cannot
  /// be met.
  private func ensureHeadroom(
    modelID: String,
    needing: Int64,
    loadConfig: ModelLoadConfig,
    kind: RouteKind
  ) async throws {
    try Task.checkCancellation()
    try enforceReloadCooldown(modelID: modelID, needing: needing)
    let requestorPriority = loadConfig.effectivePriority(for: loadConfigKind(kind))
    let reading = memoryProbe()
    let deficit = headroomDeficit(reading: reading, needing: needing)
    if deficit == 0, !reading.underPressure {
      return
    }

    let snap = snapshot()
    // Under pressure with the byte reserve already met, free at least one idle
    // model to relieve the pressure.
    let target = deficit > 0 ? deficit : 1
    let plan = EvictionPolicy.planEvictionToFree(
      candidates: snap.loaded, bytesToFree: target, requestorPriority: requestorPriority)
    if plan.isEmpty {
      // Nothing eligible to free. When the byte reserve already holds and only
      // the pressure signal is set, there is nothing more to do, so allow the load.
      if deficit == 0 {
        return
      }
      throw RouteError.insufficientHeadroom(
        modelID: modelID, needing: needing, availableBytes: reading.availableBytes)
    }

    for id in plan.idle {
      log.notice("router.headroom_evict model=\(id, privacy: .public) reason=idle")
      evict(modelID: id)
    }
    // Block new requests to busy lower-priority victims so their in-flight count
    // can drain; the request-done path preempts each one the moment it reaches
    // zero. The settle window below is the drain budget.
    let owner = UUID()
    let active = OSAllocatedUnfairLock(initialState: true)
    let priorHalt = lastHalt?.id
    defer { finishDrain(plan.busy, owner: owner) }
    for id in plan.busy {
      draining[id, default: [:]][owner] = active
      log.notice("router.preempt_drain_begin model=\(id, privacy: .public)")
    }

    let settled = try await withTaskCancellationHandler {
      var result = try await settleAndRead(needing: needing, priorHalt: priorHalt)
      if headroomDeficit(reading: result, needing: needing) > 0 {
        for id in plan.busy where draining[id]?[owner] != nil {
          try checkReclaim(priorHalt)
          log.notice("router.preempt_drain_timeout model=\(id, privacy: .public)")
          unload(modelID: id, disposition: .preempted)
        }
        result = try await settleAndRead(needing: needing, priorHalt: priorHalt)
      }
      return result
    } onCancel: {
      // A victim can finish before this admission resumes on the router actor.
      active.withLock { $0 = false }
    }
    try checkReclaim(priorHalt)
    if headroomDeficit(reading: settled, needing: needing) > 0 {
      throw RouteError.insufficientHeadroom(
        modelID: modelID, needing: needing, availableBytes: settled.availableBytes)
    }
  }

  private func checkReclaim(_ priorHalt: UUID?) throws {
    try Task.checkCancellation()
    if let lastHalt, lastHalt.id != priorHalt {
      throw RouteError.powerPaused(reason: lastHalt.reason)
    }
  }

  private func finishDrain(_ victims: [String], owner: UUID) {
    var reopened = false
    for id in victims {
      guard draining[id]?.removeValue(forKey: owner) != nil, !isDraining(id) else {
        continue
      }
      draining[id] = nil
      reopened = true
    }
    if reopened { wakeAdmissionWaiters() }
  }

  /// Refuse a contended reload of a model still inside its preemption cooldown.
  /// A reload is allowed when memory is already free, so the model returns as
  /// soon as the higher-priority load that displaced it releases its memory.
  private func enforceReloadCooldown(modelID: String, needing: Int64) throws {
    guard let stamp = preemptedAt[modelID] else {
      return
    }
    let elapsed = stamp.duration(to: waitClock.now())
    if elapsed >= .nanoseconds(preemptCooldownNanos) {
      preemptedAt[modelID] = nil
      return
    }
    let reading = memoryProbe()
    let deficit = headroomDeficit(reading: reading, needing: needing)
    if deficit > 0 {
      let elapsedMillis = Int(elapsed / .milliseconds(1))
      log.notice(
        "router.reload_cooldown model=\(modelID, privacy: .public) elapsed_ms=\(elapsedMillis, privacy: .public)"
      )
      throw RouteError.modelYielding(modelID: modelID)
    }
    preemptedAt[modelID] = nil
  }

  /// Re-read memory after eviction, waiting out the brief OS page-reclaim lag.
  /// Returns as soon as the reserve is restored, or after the last attempt.
  private func settleAndRead(needing: Int64, priorHalt: UUID?) async throws -> MemoryReading {
    var reading = memoryProbe()
    var attempt = 0
    while attempt < settleAttempts {
      let deficit = headroomDeficit(reading: reading, needing: needing)
      if deficit == 0 {
        return reading
      }
      try await waitClock.waitForReclaim(.nanoseconds(settleIntervalNanos))
      try checkReclaim(priorHalt)
      reading = memoryProbe()
      attempt += 1
    }
    return reading
  }

  /// Best-effort background pass: free idle models until the reserve is restored
  /// or no idle model remains. Used by the periodic loop and the memory-pressure
  /// event handler. Never throws; it frees what it can.
  public func enforceHeadroom() {
    let reading = memoryProbe()
    let deficit = headroomDeficit(reading: reading, needing: 0)
    if deficit == 0, !reading.underPressure {
      return
    }
    let snap = snapshot()
    let target = deficit > 0 ? deficit : 1
    // Background pressure relief has no requestor to preempt for, so it only
    // unloads idle models and never drains a busy one.
    let plan = EvictionPolicy.planEvictionToFree(candidates: snap.loaded, bytesToFree: target)
    for id in plan.idle {
      log.notice("router.headroom_evict model=\(id, privacy: .public) reason=pressure")
      evict(modelID: id)
    }
  }

  private func projectedFreedBytes(plan: [String], in snap: Snapshot) -> Int64 {
    let ids = Set(plan)
    var freed: Int64 = 0
    for candidate in snap.loaded where ids.contains(candidate.modelID) {
      freed += candidate.sizeBytes
    }
    return freed
  }

  /// Keep the observed peak separate from the estimate for a new set of load options.
  public func reservationBytes(for model: ModelDescriptor, config: ModelLoadConfig) -> Int64 {
    let estimate = config.reservationBytes(for: model)
    guard model.kind == .chat else { return estimate }
    let sample: LoadSample?
    if case .loaded(let entry) = routes[model.id] {
      sample = loadSample(entry)
    } else {
      sample = lastChatLoads[model.id]
    }
    guard let sample, sample.weightBytes == config.weightBytes(for: model),
      sample.checkpointRevision == model.checkpointRevision,
      sample.chat == config.chat, sample.contextLength == config.contextLength
    else { return estimate }
    return max(estimate, sample.peakBytes)
  }

  private func loadSample(_ entry: LoadedEntry) -> LoadSample? {
    guard entry.kind == .chat, let peak = entry.server.reportedMemory?.allocator?.peakBytes
    else { return nil }
    return LoadSample(
      weightBytes: entry.server.sizeBytes,
      checkpointRevision: entry.checkpointRevision,
      chat: entry.loadConfig.chat,
      contextLength: entry.loadConfig.contextLength,
      peakBytes: peak)
  }

  public func snapshot() -> Snapshot {
    pruneStoppedServers()
    var total: Int64 = 0
    var candidates: [EvictionCandidate] = []
    for state in routes.values {
      guard case .loaded(let entry) = state else {
        continue
      }
      let memory = entry.server.reportedMemory
      let footprint =
        memory?.footprintBytes ?? entry.loadConfig.memoryEstimate?.residentExpertWeights
        ?? entry.server.sizeBytes
      total = Int64(clamping: Int128(total) + Int128(footprint))
      candidates.append(
        EvictionCandidate(
          modelID: entry.server.modelID,
          sizeBytes: footprint,
          lastUsed: entry.lastUsed,
          inFlightRequests: entry.inFlight,
          memory: memory,
          isEmbedding: entry.kind == .embedding,
          priority: entry.loadConfig.effectivePriority(for: loadConfigKind(entry.kind)),
          pinned: entry.loadConfig.isPinned,
          loadConfig: entry.loadConfig
        ))
    }
    return Snapshot(loaded: candidates, allocatedBytes: total)
  }

  // MARK: - Trace identity

  /// Identity record for a single loaded model server. Used by the broker layer
  /// to attach `load_id` and `backend_obj` fields to per-request trace lines,
  /// and by the background sampler to enumerate currently resident servers.
  public struct LoadedModelInfo: Sendable {
    public let modelID: String
    public let kind: SwiftLMTrace.BackendKind
    public let loadID: UUID
    public let backendObjectID: String
    public let sizeBytes: Int64
    public let lastUsed: Date
    public let inFlightRequests: Int
    public let loadConfig: ModelLoadConfig

    public init(
      modelID: String,
      kind: SwiftLMTrace.BackendKind,
      loadID: UUID,
      backendObjectID: String,
      sizeBytes: Int64,
      lastUsed: Date,
      inFlightRequests: Int,
      loadConfig: ModelLoadConfig
    ) {
      self.modelID = modelID
      self.kind = kind
      self.loadID = loadID
      self.backendObjectID = backendObjectID
      self.sizeBytes = sizeBytes
      self.lastUsed = lastUsed
      self.inFlightRequests = inFlightRequests
      self.loadConfig = loadConfig
    }
  }

  /// Return `(loadID, backendObjectID)` for a loaded model server, or `nil`.
  public func loadInfo(
    modelID: String,
    kind: SwiftLMTrace.BackendKind
  ) -> (loadID: UUID, backendObjectID: String)? {
    pruneStoppedServers()
    guard let state = routes[modelID], case .loaded(let entry) = state, entry.kind == kind else {
      return nil
    }
    return (entry.loadID, entry.backendObjectID)
  }

  public func chatLoadInfo(modelID: String) -> (loadID: UUID, backendObjectID: String)? {
    loadInfo(modelID: modelID, kind: .chat)
  }

  public func embeddingLoadInfo(modelID: String) -> (loadID: UUID, backendObjectID: String)? {
    loadInfo(modelID: modelID, kind: .embedding)
  }

  public func videoLoadInfo(modelID: String) -> (loadID: UUID, backendObjectID: String)? {
    loadInfo(modelID: modelID, kind: .video)
  }

  /// Cache inspection must not load a model or renew its idle timeout.
  public func residentChat(modelID: String) -> ModelServer? {
    pruneStoppedServers()
    guard case .loaded(let entry) = routes[modelID], entry.kind == .chat else { return nil }
    return entry.server
  }

  /// Enumerate every currently resident model server.
  public func loadedModelInfos() -> [LoadedModelInfo] {
    pruneStoppedServers()
    var infos: [LoadedModelInfo] = []
    for state in routes.values {
      guard case .loaded(let entry) = state else {
        continue
      }
      infos.append(
        LoadedModelInfo(
          modelID: entry.server.modelID,
          kind: entry.kind,
          loadID: entry.loadID,
          backendObjectID: entry.backendObjectID,
          sizeBytes: entry.server.sizeBytes,
          lastUsed: entry.lastUsed,
          inFlightRequests: entry.inFlight,
          loadConfig: entry.loadConfig
        ))
    }
    return infos
  }

  // MARK: - Routing

  public enum RouteError: Error, Equatable {
    case insufficientHeadroom(modelID: String, needing: Int64, availableBytes: Int64)
    case backendLaunchFailed(modelID: String)
    case concurrencyLimitExceeded(modelID: String, limit: Int)
    case loadConfigConflict(modelID: String)
    case queueDrained(modelID: String)
    case wrongKindForChat(modelID: String)
    case wrongKindForEmbedding(modelID: String)
    case powerPaused(reason: String)
    /// The model is being preempted, or was just preempted and is in its reload
    /// cooldown, for a higher-priority load. Retriable once that load releases.
    case modelYielding(modelID: String)
  }

  public func routeAndBegin(
    _ model: ModelDescriptor,
    kind: SwiftLMTrace.BackendKind = .chat,
    loadConfig: ModelLoadConfig? = nil,
    requestID: UUID? = nil,
    cluster: Bool = false
  ) async throws -> ModelServer {
    try Task.checkCancellation()
    pendingRoutes[model.id, default: 0] += 1
    defer { finishAdmission(model.id) }
    let effectiveLoadConfig = resolvedConfig(model.id, kind: kind, requested: loadConfig)
    let requestorPriority = effectiveLoadConfig.effectivePriority(for: loadConfigKind(kind))
    let expiry = waitClock.now().advanced(by: .nanoseconds(queueTimeoutNanos))
    let deadline = QueueDeadline(expires: expiry)
    defer { finishAdmissionRetry(deadline) }
    BackendTrace.notice(
      phase: TracePhase.Router.routeBegin.rawValue,
      context: TraceContext(modelID: model.id, modelKind: kind, requestID: requestID),
      snapshot: .current()
    )
    var routed: RoutedServer?
    defer {
      BackendTrace.notice(
        phase: TracePhase.Router.routeEnd.rawValue,
        context: TraceContext(
          modelID: model.id,
          modelKind: kind,
          loadID: routed?.loadID,
          backendObjectID: routed?.backendObj,
          requestID: requestID
        ),
        snapshot: .current()
      )
    }
    while true {
      do {
        let result = try await attemptRoute(
          model, kind: kind, loadConfig: loadConfig, deadline: deadline, cluster: cluster)
        routed = result
        if Task.isCancelled {
          requestDone(modelID: model.id, kind: kind, requestID: requestID)
          throw CancellationError()
        }
        return result.server
      } catch let error as RouteError where Self.isAdmissionFailure(error) {
        // Cannot be served right now but may be once memory frees: park in the
        // admission queue until woken or the request's deadline passes.
        if waitClock.now() >= deadline.expires {
          throw error
        }
        switch try await waitForAdmission(priority: requestorPriority, until: deadline) {
        case .retry:
          continue
        case .timedOut, .queueFull:
          throw error
        case .drained:
          throw RouteError.queueDrained(modelID: model.id)
        case .powerPaused(let reason):
          throw RouteError.powerPaused(reason: reason)
        }
      }
    }
  }

  /// Whether `error` means "cannot be served right now but may be retried once
  /// memory frees": the load cannot get headroom, or a model is mid-preemption or
  /// in its reload cooldown. Everything else surfaces immediately.
  private static func isAdmissionFailure(_ error: RouteError) -> Bool {
    switch error {
    case .insufficientHeadroom, .modelYielding:
      return true
    case .backendLaunchFailed, .concurrencyLimitExceeded, .loadConfigConflict, .queueDrained,
      .wrongKindForChat, .wrongKindForEmbedding, .powerPaused:
      return false
    }
  }

  /// Only an explicit chat preload may select a different backend.
  private func validateBackend(
    modelID: String, kind: RouteKind, requested: ModelLoadConfig?, cluster: Bool
  ) throws {
    if kind == .chat, requested != nil, !cluster { return }
    let current: ModelLoadConfig?
    switch routes[modelID] {
    case .loaded(let entry): current = entry.loadConfig
    case .loading(let entry): current = entry.config
    case nil: current = releasedModels[modelID]?.config
    }
    if cluster {
      guard kind == .chat, let current, current.chat?.cluster != nil,
        requested == nil || requested?.normalized(for: .chat) == current
      else { throw RouteError.loadConfigConflict(modelID: modelID) }
    } else if current?.chat?.cluster != nil || requested?.chat?.cluster != nil {
      throw RouteError.loadConfigConflict(modelID: modelID)
    }
  }

  private func attemptRoute(
    _ model: ModelDescriptor,
    kind: SwiftLMTrace.BackendKind,
    loadConfig: ModelLoadConfig?,
    deadline: QueueDeadline,
    cluster: Bool
  ) async throws -> RoutedServer {
    if powerHalted {
      throw RouteError.powerPaused(reason: powerHaltReason ?? "battery")
    }
    try validateRouteKind(model: model, kind: kind)
    routeAcquire: while true {
      pruneStoppedServers()
      try validateBackend(modelID: model.id, kind: kind, requested: loadConfig, cluster: cluster)
      guard let state = routes[model.id] else { break }
      switch state {
      case .loaded(let entry):
        let decision = try await admitLoaded(
          entry: entry,
          model: model,
          kind: kind,
          loadConfig: loadConfig,
          deadline: deadline)
        switch decision {
        case .served(let routed):
          return routed
        case .reload:
          break routeAcquire
        case .retry:
          continue routeAcquire
        }
      case .loading(let loading):
        if let loadConfig, loading.config != loadConfig.normalized(for: loadConfigKind(kind)) {
          throw RouteError.loadConfigConflict(modelID: model.id)
        }
        return try await awaitLoading(
          loading: loading,
          model: model,
          kind: kind,
          loadConfig: loading.config,
          deadline: deadline)
      }
    }
    return try await spawnAndBegin(
      model: model, kind: kind, requested: loadConfig, deadline: deadline, cluster: cluster)
  }

  /// Decide how to serve a request that found `model` already loaded: admit it,
  /// tear the entry down to reload, or wait for a concurrency slot and retry.
  private func admitLoaded(
    entry: LoadedEntry,
    model: ModelDescriptor,
    kind: RouteKind,
    loadConfig: ModelLoadConfig?,
    deadline: QueueDeadline
  ) async throws -> LoadedDecision {
    if isDraining(model.id) {
      throw RouteError.modelYielding(modelID: model.id)
    }
    let effectiveLoadConfig = (loadConfig ?? .default).normalized(for: loadConfigKind(kind))
    if entry.kind != kind || (loadConfig != nil && entry.loadConfig != effectiveLoadConfig) {
      if entry.inFlight > 0 {
        throw RouteError.loadConfigConflict(modelID: model.id)
      }
      unload(modelID: model.id, disposition: .unloaded)
      return .reload
    }
    if let concurrencyLimit = concurrencyLimit(for: entry, since: deadline.firstWait),
      entry.inFlight >= concurrencyLimit
    {
      finishAdmissionRetry(deadline)
      let slot = try await waitForConcurrencySlot(modelID: model.id, deadline: deadline)
      switch slot {
      case .retry:
        return .retry
      case .timedOut, .queueFull:
        throw RouteError.concurrencyLimitExceeded(modelID: model.id, limit: concurrencyLimit)
      case .drained:
        throw RouteError.queueDrained(modelID: model.id)
      case .powerPaused(let reason):
        throw RouteError.powerPaused(reason: reason)
      }
    }
    var admitted = entry
    try validateEmbeddingHeadroom(entry.loadConfig, kind: kind, modelID: model.id)
    admitted.lastUsed = Date()
    admitted.inFlight += 1
    routes[model.id] = .loaded(admitted)
    return .served(
      RoutedServer(
        server: admitted.server,
        loadID: admitted.loadID,
        backendObj: admitted.backendObjectID))
  }

  private func validateEmbeddingHeadroom(
    _ config: ModelLoadConfig, kind: RouteKind, modelID: String, unreservedBytes: Int64 = 0
  ) throws {
    guard kind == .embedding, let estimate = config.memoryEstimate else { return }
    let reading = memoryProbe()
    guard !reading.underPressure,
      headroomDeficit(reading: reading, needing: unreservedBytes) == 0
    else {
      throw RouteError.insufficientHeadroom(
        modelID: modelID, needing: estimate.totalBytes, availableBytes: reading.availableBytes)
    }
  }

  private func admitLoadedEmbedding(_ entry: LoadedEntry, modelID: String) throws {
    guard entry.kind == .embedding, entry.loadConfig.memoryEstimate != nil else { return }
    routes[modelID] = .loaded(entry)
    do {
      try validateEmbeddingHeadroom(entry.loadConfig, kind: entry.kind, modelID: modelID)
    } catch {
      evict(modelID: modelID)
      throw error
    }
  }

  /// Join an in-progress load for `model` and admit this request to it.
  private func awaitLoading(
    loading: LoadingEntry,
    model: ModelDescriptor,
    kind: RouteKind,
    loadConfig: ModelLoadConfig,
    deadline: QueueDeadline
  ) async throws -> RoutedServer {
    if loading.kind != kind {
      throw RouteError.loadConfigConflict(modelID: model.id)
    }
    log.debug(
      "router.load_wait model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public)"
    )
    let server = try await finishLoad(
      model: model, kind: kind, loading: loading, loadConfig: loadConfig, deadline: deadline)
    let info = loadInfo(modelID: model.id, kind: kind)
    if info == nil {
      log.fault(
        "router.load_info_missing model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public)"
      )
    }
    return RoutedServer(server: server, loadID: info?.loadID, backendObj: info?.backendObjectID)
  }

  /// Make room, spawn `model`, and admit this request to it.
  private func spawnAndBegin(
    model: ModelDescriptor,
    kind: RouteKind,
    requested: ModelLoadConfig?,
    deadline: QueueDeadline,
    cluster: Bool
  ) async throws -> RoutedServer {
    let saved = releasedModels[model.id]
    var loadConfig = resolvedConfig(model.id, kind: kind, requested: requested)
    if kind == .chat, requested == nil, saved == nil, loadConfig.memoryEstimate == nil {
      loadConfig.memoryEstimate = try automaticChatEstimate?(model)
    } else if kind == .video, loadConfig.memoryEstimate == nil {
      loadConfig.memoryEstimate = try ChatMemoryEstimate.defaultIndexedVideo(model)
    } else if kind == .embedding, loadConfig.memoryEstimate == nil {
      loadConfig.memoryEstimate = try embeddingMemoryEstimate(for: model, config: loadConfig)
    }
    let reservation = reservationBytes(for: model, config: loadConfig)
    try await ensureHeadroom(
      modelID: model.id, needing: reservation, loadConfig: loadConfig, kind: kind)
    try Task.checkCancellation()
    // Another request may have created the route while memory settled.
    if routes[model.id] != nil {
      return try await attemptRoute(
        model, kind: kind, loadConfig: requested, deadline: deadline, cluster: cluster)
    }
    try validateEmbeddingHeadroom(
      loadConfig, kind: kind, modelID: model.id, unreservedBytes: reservation)
    guard saved?.loadID == releasedModels[model.id]?.loadID else {
      throw RouteError.queueDrained(modelID: model.id)
    }
    if let saved, saved.kind != kind || saved.config != loadConfig {
      unload(modelID: model.id)
    }
    let loadTask = Task { [loadConfig] in
      try await spawner(model, kind, loadConfig)
    }
    let loading = LoadingEntry(
      kind: kind,
      needingBytes: reservation,
      config: loadConfig,
      checkpointRevision: model.checkpointRevision,
      task: loadTask)
    routes[model.id] = .loading(loading)
    let server = try await finishLoad(
      model: model, kind: kind, loading: loading, loadConfig: loadConfig, deadline: deadline)
    let info = loadInfo(modelID: model.id, kind: kind)
    if info == nil {
      log.fault(
        "router.load_info_missing model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public)"
      )
    }
    return RoutedServer(server: server, loadID: info?.loadID, backendObj: info?.backendObjectID)
  }

  public func routeEmbeddingAndBegin(
    _ model: ModelDescriptor,
    loadConfig: ModelLoadConfig? = nil
  ) async throws -> ModelServer {
    try await routeAndBegin(model, kind: .embedding, loadConfig: loadConfig)
  }

  public func routeVideoAndBegin(
    _ model: ModelDescriptor,
    loadConfig: ModelLoadConfig? = nil,
    requestID: UUID? = nil
  ) async throws -> ModelServer {
    try await routeAndBegin(model, kind: .video, loadConfig: loadConfig, requestID: requestID)
  }

  private func validateRouteKind(model: ModelDescriptor, kind: RouteKind) throws {
    switch kind {
    case .embedding:
      guard model.kind == .embedding else {
        throw RouteError.wrongKindForEmbedding(modelID: model.id)
      }
    case .chat, .video:
      guard model.kind != .embedding else {
        throw RouteError.wrongKindForChat(modelID: model.id)
      }
    }
  }

  private func loadConfigKind(_ kind: RouteKind) -> ModelKind {
    switch kind {
    case .embedding:
      return .embedding
    case .chat, .video:
      return .chat
    }
  }

  private func concurrencyLimit(
    for entry: LoadedEntry, since: ContinuousClock.Instant?
  ) -> Int? {
    let priority = RequestPriority.current.effective(since: since, now: priorityClock())
    return concurrencyLimit(for: entry, priority: priority)
  }

  private func concurrencyLimit(for entry: LoadedEntry, priority: RequestPriority) -> Int? {
    switch entry.kind {
    case .chat:
      if entry.loadConfig.chat?.cluster != nil { return 1 }
      guard let options = entry.loadConfig.chat, options.preemption else {
        return chatMaxConcurrency
      }
      // Reserve admission for higher priorities even when another request waits in SwiftLM.
      switch priority {
      case .foreground: return options.connectionLimit
      case .normal: return options.connectionLimit - 1
      case .background: return options.connectionLimit - options.suspendedSlots
      }
    case .embedding:
      if entry.loadConfig.memoryEstimate != nil { return 1 }
      // Forward concurrency is enforced by the embedding host's job queue
      // (EmbeddingJobQueue); admitting here and queueing there keeps bulk
      // clients from seeing 429s while a forward is busy.
      return nil
    case .video:
      return nil
    }
  }

  private func pruneStoppedServers() {
    let stoppedEntries = routes.compactMap { modelID, state -> (String, LoadedEntry)? in
      guard case .loaded(let entry) = state, !entry.server.isRunning else {
        return nil
      }
      return (modelID, entry)
    }
    for (modelID, entry) in stoppedEntries {
      if entry.loadConfig.chat?.cluster != nil {
        release(modelID, entry: entry)
        continue
      }
      removeRoute(modelID: modelID)
      log.notice(
        "router.model_pruned model=\(modelID, privacy: .public) kind=\(entry.kind.rawValue, privacy: .public) reason=server_exited"
      )
      BackendTrace.notice(
        phase: TracePhase.Router.modelUnloaded.rawValue,
        context: TraceContext(
          modelID: modelID,
          modelKind: entry.kind,
          loadID: entry.loadID,
          backendObjectID: entry.backendObjectID
        ),
        snapshot: .current(),
        extras: ["reason": "server_exited"]
      )
      eventSink(.modelUnloaded(modelID: modelID, kind: entry.kind))
    }
  }

  public func clusterDone(
    modelID: String, server: any ModelServer, requestID: UUID, interrupted: Bool
  ) {
    guard case .loaded(let entry) = routes[modelID], entry.server === server,
      entry.loadConfig.chat?.cluster != nil
    else { return }
    if interrupted || !server.isRunning {
      // An interrupted coordinator can still have a partial reply on its channel.
      release(modelID, entry: entry)
    } else {
      requestDone(modelID: modelID, requestID: requestID)
    }
  }

  public func requestDone(
    modelID: String,
    kind: SwiftLMTrace.BackendKind = .chat,
    requestID: UUID? = nil
  ) {
    guard let state = routes[modelID], case .loaded(var entry) = state, entry.kind == kind else {
      log.fault(
        """
        router.request_done_unknown_model model=\(modelID, privacy: .public) \
        kind=\(kind.rawValue, privacy: .public) \
        request_id=\(requestID?.uuidString ?? "none", privacy: .public)
        """
      )
      return
    }
    if entry.inFlight > 0 { entry.inFlight -= 1 }
    entry.lastUsed = Date()
    routes[modelID] = .loaded(entry)
    if entry.inFlight == 0, isDraining(modelID) {
      // A victim being preempted has finished its last in-flight request, so
      // reclaim it now rather than waiting for the force-evict at the timeout.
      unload(modelID: modelID, disposition: .preempted)
    } else {
      wakeNextConcurrencyWaiter(modelID: modelID)
    }
    logRequestDone(entry: entry, requestID: requestID)
  }

  public func embeddingRequestDone(modelID: String) {
    requestDone(modelID: modelID, kind: .embedding)
  }

  public func videoRequestDone(modelID: String, requestID: UUID? = nil) {
    requestDone(modelID: modelID, kind: .video, requestID: requestID)
  }

  private func logRequestDone(entry: LoadedEntry, requestID: UUID?) {
    switch entry.kind {
    case .embedding:
      log.debug(
        "router.embedding_request_done model=\(entry.server.modelID, privacy: .public) in_flight=\(entry.inFlight, privacy: .public)"
      )
      BackendTrace.debug(
        phase: TracePhase.Router.embeddingRequestDone.rawValue,
        context: TraceContext(
          modelID: entry.server.modelID,
          modelKind: entry.kind,
          loadID: entry.loadID,
          backendObjectID: entry.backendObjectID,
          requestID: requestID
        ),
        snapshot: .current(),
        extras: ["inflight": "\(entry.inFlight)"]
      )
    case .chat, .video:
      log.notice(
        """
        router.request_done model=\(entry.server.modelID, privacy: .public) \
        kind=\(entry.kind.rawValue, privacy: .public) \
        request_id=\(requestID?.uuidString ?? "none", privacy: .public) \
        in_flight=\(entry.inFlight, privacy: .public)
        """
      )
      BackendTrace.notice(
        phase: TracePhase.Router.requestDone.rawValue,
        context: TraceContext(
          modelID: entry.server.modelID,
          modelKind: entry.kind,
          loadID: entry.loadID,
          backendObjectID: entry.backendObjectID,
          requestID: requestID
        ),
        snapshot: .current(),
        extras: ["inflight": "\(entry.inFlight)"]
      )
    }
  }

  // MARK: - Concurrency queue

  struct WaitClock: Sendable {
    typealias Scheduler =
      @Sendable (ContinuousClock.Instant, @escaping @Sendable () -> Void) -> () -> Void

    var now: @Sendable () -> ContinuousClock.Instant = { .now }
    var waitForReclaim: @Sendable (Duration) async throws -> Void = { interval in
      try await ContinuousClock().sleep(for: interval)
    }
    var schedule: Scheduler = { deadline, fire in
      let task = Task {
        if await wait(until: deadline) { fire() }
      }
      return { task.cancel() }
    }

    private static func wait(until deadline: ContinuousClock.Instant) async -> Bool {
      do {
        try await ContinuousClock().sleep(until: deadline)
        return !Task.isCancelled
      } catch {
        return false
      }
    }
  }

  func setWaitClock(_ clock: WaitClock) {
    waitClock = clock
  }

  /// Set the wait budget for subsequent requests.
  public func setQueueTimeoutNanos(_ nanos: UInt64) {
    queueTimeoutNanos = nanos
  }

  /// Suspend until a slot for `modelID` frees. The caller re-checks state after
  /// `.retry`, since a fresh request may have taken the freed slot first.
  private func waitForConcurrencySlot(
    modelID: String,
    deadline: QueueDeadline,
    priority: Int = 0
  ) async throws -> WaitOutcome {
    try Task.checkCancellation()
    guard waitClock.now() < deadline.expires else { return .timedOut }
    let waiterID = UUID()
    let retry = deadline.firstWait != nil
    let since = deadline.firstWait ?? priorityClock()
    deadline.firstWait = since
    let cancelTimer = waitClock.schedule(deadline.expires) { [weak self] in
      guard let self else { return }
      Task { await self.expireConcurrencyWaiter(modelID: modelID, waiterID: waiterID) }
    }
    defer { cancelTimer() }
    let outcome = await withTaskCancellationHandler {
      await withCheckedContinuation { continuation in
        let waiter = ConcurrencyWaiter(
          id: waiterID,
          deadline: deadline,
          priority: priority,
          since: since,
          continuation: continuation)
        // A request can lose its slot between the wakeup and the next actor turn.
        if retry, let index = concurrencyWaiters[modelID]?.firstIndex(where: { $0.since > since }) {
          concurrencyWaiters[modelID]?.insert(waiter, at: index)
        } else {
          concurrencyWaiters[modelID, default: []].append(waiter)
        }
      }
    } onCancel: {
      Task { await self.expireConcurrencyWaiter(modelID: modelID, waiterID: waiterID) }
    }
    // A slot can open after expiry but before the timer task runs on this actor.
    if Task.isCancelled || (outcome == .retry && waitClock.now() >= deadline.expires) {
      if outcome == .retry, modelID != Self.admissionWaiterKey {
        wakeNextConcurrencyWaiter(modelID: modelID)
      }
      try Task.checkCancellation()
      return .timedOut
    }
    return outcome
  }

  /// Resume a still-queued waiter with `.timedOut` after its timeout elapsed. A
  /// no-op if the waiter was already woken or drained, since its id is gone.
  private func expireConcurrencyWaiter(modelID: String, waiterID: UUID) {
    guard var waiters = concurrencyWaiters[modelID],
      let index = waiters.firstIndex(where: { $0.id == waiterID })
    else {
      return
    }
    let waiter = waiters.remove(at: index)
    concurrencyWaiters[modelID] = waiters.isEmpty ? nil : waiters
    waiter.continuation.resume(returning: .timedOut)
  }

  /// Promote waiting requests before selecting the next available slot.
  private func wakeNextConcurrencyWaiter(modelID: String) {
    guard var waiters = concurrencyWaiters[modelID],
      case .loaded(let entry) = routes[modelID]
    else { return }
    let now = priorityClock()
    let eligible = waiters.indices.filter { index in
      let waiter = waiters[index]
      let priority = waiter.requestPriority.effective(since: waiter.since, now: now)
      guard let limit = concurrencyLimit(for: entry, priority: priority) else { return true }
      return entry.inFlight < limit
    }
    let candidates = eligible.map { (waiters[$0].requestPriority, waiters[$0].since) }
    guard let selected = RequestPriority.nextIndex(candidates, now: now) else { return }
    let waiter = waiters.remove(at: eligible[selected])
    concurrencyWaiters[modelID] = waiters.isEmpty ? nil : waiters
    waiter.continuation.resume(returning: .retry)
  }

  /// Resume every waiter for `modelID` with `outcome`, used when queued work can
  /// no longer proceed.
  private func drainConcurrencyWaiters(
    modelID: String,
    outcome: WaitOutcome = .drained
  ) {
    guard let waiters = concurrencyWaiters.removeValue(forKey: modelID) else {
      return
    }
    for waiter in waiters {
      waiter.continuation.resume(returning: outcome)
    }
  }

  // MARK: - Admission queue

  /// Park a load that cannot be admitted yet until memory frees or the request's
  /// deadline passes. Returns a typed outcome so the caller can propagate a
  /// power-stop cancellation distinctly from a timeout or teardown.
  /// Returns `.queueFull` when the queue
  /// is full. Reuses the concurrency waiter's timer under a reserved key so no
  /// second timer is introduced.
  private func waitForAdmission(priority: Int, until deadline: QueueDeadline) async throws
    -> WaitOutcome
  {
    finishAdmissionRetry(deadline)
    let parked = concurrencyWaiters[Self.admissionWaiterKey]?.count ?? 0
    if parked >= self.maxAdmissionWaiters {
      return .queueFull
    }
    return try await waitForConcurrencySlot(
      modelID: Self.admissionWaiterKey,
      deadline: deadline,
      priority: priority)
  }

  /// Each memory release gives every parked request one retry.
  private func wakeAdmissionWaiters() {
    guard let waiters = concurrencyWaiters[Self.admissionWaiterKey] else { return }
    for waiter in waiters { waiter.canRetryAdmission = true }
    resumeNextAdmission()
  }

  private func finishAdmissionRetry(_ deadline: QueueDeadline) {
    guard admissionTurn === deadline else { return }
    admissionTurn = nil
    resumeNextAdmission()
  }

  /// Swift may run resumed tasks in any order. Let one request reserve memory
  /// or yield before the next request checks available memory.
  private func resumeNextAdmission() {
    let key = Self.admissionWaiterKey
    guard admissionTurn == nil, var waiters = concurrencyWaiters[key],
      let priority = waiters.lazy.filter(\.canRetryAdmission).map(\.priority).max(),
      let index = waiters.firstIndex(where: { $0.canRetryAdmission && $0.priority == priority })
    else { return }
    let waiter = waiters.remove(at: index)
    concurrencyWaiters[key] = waiters.isEmpty ? nil : waiters
    admissionTurn = waiter.deadline
    waiter.continuation.resume(returning: .retry)
  }

  // MARK: - Battery throttle

  /// Inter-request embedding pacing in nanoseconds for the embeddings handler to
  /// sleep before releasing a request's slot. Zero when not throttled.
  public func embeddingPacing() -> UInt64 {
    embeddingPacingNanos
  }

  /// True while the battery throttle is at `hard` and the router refuses new
  /// work. Exposed for tests and diagnostics.
  public func isPowerHalted() -> Bool {
    powerHalted
  }

  public func powerPauseReason() -> String? {
    powerHaltReason
  }

  /// Apply a battery throttle level: cap embedding concurrency, set inter-request
  /// pacing, forward the level to every loaded embedding server so it can shrink
  /// the GPU cache, and at `hard` halt admission so new chat and embedding
  /// requests are refused while in-flight requests drain. Concurrency is never
  /// raised above the configured ceiling, and `none` restores the configured cap
  /// with zero pacing and clears the halt.
  public func applyPowerThrottle(
    _ level: PowerThrottleLevel,
    haltReason: String = "battery"
  ) {
    let concurrency: Int?
    let pacingNanos: UInt64
    switch level {
    case .none:
      concurrency = configuredEmbeddingMaxConcurrency
      pacingNanos = 0
    case .mild:
      concurrency = cappedEmbeddingConcurrency(ceiling: 2)
      pacingNanos = 75_000_000
    case .hard:
      concurrency = cappedEmbeddingConcurrency(ceiling: 1)
      pacingNanos = 250_000_000
    }
    embeddingMaxConcurrency = concurrency
    embeddingPacingNanos = pacingNanos
    currentThrottleLevel = level
    powerHalted = (level == .hard)
    if powerHalted {
      lastHalt = (UUID(), haltReason)
      draining.removeAll()
    }
    let wireLevel = wireThrottleLevel(level)
    for state in routes.values {
      if case .loaded(let entry) = state, entry.kind == .embedding {
        entry.server.applyPowerThrottle(wireLevel)
      }
    }
    if let powerHaltReason {
      for modelID in Array(concurrencyWaiters.keys) {
        drainConcurrencyWaiters(
          modelID: modelID,
          outcome: .powerPaused(reason: powerHaltReason)
        )
      }
    }
    log.notice(
      """
      router.power_throttle_applied level=\(level.rawValue, privacy: .public) \
      halted=\(self.powerHalted, privacy: .public) \
      embedding_concurrency=\(concurrency ?? -1, privacy: .public) \
      pacing_ms=\(pacingNanos / 1_000_000, privacy: .public)
      """
    )
  }

  /// The throttled concurrency: `ceiling`, clamped so it never exceeds the
  /// configured ceiling. Returns `ceiling` when no limit was configured.
  private func cappedEmbeddingConcurrency(ceiling: Int) -> Int? {
    guard let configured = configuredEmbeddingMaxConcurrency else {
      return ceiling
    }
    return min(configured, ceiling)
  }

  private func wireThrottleLevel(_ level: PowerThrottleLevel) -> WireThrottleLevel {
    switch level {
    case .none:
      return .none
    case .mild:
      return .mild
    case .hard:
      return .hard
    }
  }

  public func unload(modelID: String) {
    if let saved = releasedModels.removeValue(forKey: modelID), routes[modelID] == nil {
      log.notice("router.release_forgotten model=\(modelID, privacy: .public)")
      eventSink(.modelUnloaded(modelID: modelID, kind: saved.kind))
    }
    unload(modelID: modelID, disposition: .unloaded)
  }

  private func evict(modelID: String) {
    unload(modelID: modelID, disposition: .evicted)
  }

  /// The single teardown path: remove `modelID` and release everything parked
  /// behind it. Drains queued concurrency waiters so none hangs, clears any
  /// draining flag, and resumes admission waiters because memory just freed
  /// (a loaded model's RSS or a loading model's reservation).
  /// Returns the removed state, or nil if it was already gone; the caller emits
  /// the lifecycle event for why it left.
  @discardableResult
  private func removeRoute(modelID: String) -> RouteState? {
    drainConcurrencyWaiters(modelID: modelID, outcome: .drained)
    draining[modelID] = nil
    guard let state = routes.removeValue(forKey: modelID) else {
      return nil
    }
    wakeAdmissionWaiters()
    return state
  }

  private func unload(modelID: String, disposition: UnloadDisposition) {
    guard let state = removeRoute(modelID: modelID) else {
      return
    }
    switch state {
    case .loaded(let entry):
      if let sample = loadSample(entry) {
        lastChatLoads[modelID] = sample
        log.debug("router.load_peak_recorded bytes=\(sample.peakBytes, privacy: .public)")
      }
      entry.server.shutdown()
      reportUnload(modelID: modelID, entry: entry, disposition: disposition)
    case .loading(let loading):
      loading.task.cancel()
      log.notice(
        "router.load_cancelled model=\(modelID, privacy: .public) kind=\(loading.kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public)"
      )
      eventSink(
        .modelLoadCancelled(
          modelID: modelID,
          kind: loading.kind,
          loadID: loading.id.uuidString
        ))
    }
  }

  /// Log, trace, and publish the lifecycle event for a loaded model leaving the
  /// router under `disposition`. Preemption also stamps the reload cooldown.
  private func reportUnload(
    modelID: String,
    entry: LoadedEntry,
    disposition: UnloadDisposition
  ) {
    let traceContext = TraceContext(
      modelID: modelID,
      modelKind: entry.kind,
      loadID: entry.loadID,
      backendObjectID: entry.backendObjectID
    )
    let reason: String
    let event: RouterLifecycleEvent
    let tracePhase: String
    switch disposition {
    case .released:
      reason = "released"
      event = .modelReleased(modelID: modelID, kind: entry.kind)
      tracePhase = TracePhase.Router.modelUnloaded.rawValue
    case .unloaded:
      reason = "unloaded"
      event = .modelUnloaded(modelID: modelID, kind: entry.kind)
      tracePhase = TracePhase.Router.modelUnloaded.rawValue
    case .evicted:
      reason = "evicted"
      event = .modelEvicted(modelID: modelID, kind: entry.kind)
      tracePhase = TracePhase.Router.modelEvicted.rawValue
    case .preempted:
      preemptedAt[modelID] = waitClock.now()
      reason = "preempted"
      event = .modelPreempted(modelID: modelID, kind: entry.kind)
      tracePhase = TracePhase.Router.modelEvicted.rawValue
    }
    log.notice(
      "router.model_\(reason, privacy: .public) model=\(modelID, privacy: .public) kind=\(entry.kind.rawValue, privacy: .public)"
    )
    BackendTrace.notice(
      phase: tracePhase,
      context: traceContext,
      snapshot: .current(),
      extras: ["reason": reason]
    )
    eventSink(event)
  }

  @discardableResult
  public func shutdownAll() -> [String] {
    let modelIDs = Set(routes.keys).union(releasedModels.keys).sorted()
    log.notice("router.shutdown_all count=\(modelIDs.count, privacy: .public)")
    for modelID in modelIDs {
      unload(modelID: modelID)
    }
    drainConcurrencyWaiters(modelID: Self.admissionWaiterKey, outcome: .drained)
    return modelIDs
  }

  private func finishLoad(
    model: ModelDescriptor,
    kind: RouteKind,
    loading: LoadingEntry,
    loadConfig: ModelLoadConfig,
    deadline: QueueDeadline
  ) async throws -> ModelServer {
    // The loading entry already reserves this model's memory.
    finishAdmissionRetry(deadline)
    let server: ModelServer
    do {
      server = try await loading.task.value
    } catch {
      let errorDescription = String(describing: error)
      if clearLoadingIfCurrent(modelID: model.id, loading: loading) {
        if releasedModels[model.id] != nil { restoreFailures += 1 }
        log.error(
          "router.backend_launch_failed model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public) err=\(errorDescription, privacy: .public)"
        )
        eventSink(
          .backendLaunchFailed(
            modelID: model.id,
            kind: kind,
            errorDescription: errorDescription
          ))
      }
      throw RouteError.backendLaunchFailed(modelID: model.id)
    }

    guard let state = routes[model.id] else {
      server.shutdown()
      log.notice(
        "router.load_discarded model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public) reason=unloaded"
      )
      throw RouteError.backendLaunchFailed(modelID: model.id)
    }

    switch state {
    case .loaded(var entry):
      guard entry.loadID == loading.id else {
        if server !== entry.server { server.shutdown() }
        throw RouteError.queueDrained(modelID: model.id)
      }
      while let concurrencyLimit = concurrencyLimit(for: entry, since: deadline.firstWait),
        entry.inFlight >= concurrencyLimit
      {
        let slot = try await waitForConcurrencySlot(modelID: model.id, deadline: deadline)
        switch slot {
        case .retry:
          break
        case .timedOut, .queueFull:
          throw RouteError.concurrencyLimitExceeded(
            modelID: model.id,
            limit: concurrencyLimit
          )
        case .drained:
          throw RouteError.queueDrained(modelID: model.id)
        case .powerPaused(let reason):
          throw RouteError.powerPaused(reason: reason)
        }
        guard case .loaded(let refreshed)? = routes[model.id], refreshed.loadID == loading.id else {
          throw RouteError.backendLaunchFailed(modelID: model.id)
        }
        entry = refreshed
      }
      try validateEmbeddingHeadroom(entry.loadConfig, kind: kind, modelID: model.id)
      entry.lastUsed = Date()
      entry.inFlight += 1
      routes[model.id] = .loaded(entry)
      return entry.server
    case .loading(let current) where current.id == loading.id:
      var entry = LoadedEntry(
        server: server,
        kind: kind,
        loadID: loading.id,
        loadConfig: loadConfig,
        checkpointRevision: loading.checkpointRevision
      )
      try admitLoadedEmbedding(entry, modelID: model.id)
      entry.inFlight = 1
      routes[model.id] = .loaded(entry)
      if releasedModels.removeValue(forKey: model.id) != nil { restoreCount += 1 }
      if kind == .embedding {
        server.applyPowerThrottle(wireThrottleLevel(currentThrottleLevel))
      }
      log.notice(
        "router.model_spawned model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public)"
      )
      BackendTrace.notice(
        phase: TracePhase.Router.modelSpawned.rawValue,
        context: TraceContext(
          modelID: model.id,
          modelKind: kind,
          loadID: entry.loadID,
          backendObjectID: entry.backendObjectID
        ),
        snapshot: .current()
      )
      eventSink(.modelSpawned(modelID: model.id, kind: kind))
      return server
    case .loading:
      server.shutdown()
      log.fault(
        "router.load_stale model=\(model.id, privacy: .public) kind=\(kind.rawValue, privacy: .public) load_id=\(loading.id.uuidString, privacy: .public)"
      )
      throw RouteError.backendLaunchFailed(modelID: model.id)
    }
  }

  private func clearLoadingIfCurrent(modelID: String, loading: LoadingEntry) -> Bool {
    guard let state = routes[modelID], case .loading(let current) = state,
      current.id == loading.id
    else {
      return false
    }
    removeRoute(modelID: modelID)
    return true
  }
}

// MARK: - ModelRouter

extension ModelRouter {
  public struct WeightStatus: Sendable {
    public let released: Bool
    public let restoring: Bool
    public let restores: Int
    public let restoreFailures: Int
    public let releasedIDs: [String]
    public let loading: Int
    public let running: Int
    public let queued: Int
    public let paused: Bool
  }

  public func weightStatus() -> WeightStatus {
    pruneStoppedServers()
    var loading = 0
    var running = 0
    for state in routes.values {
      switch state {
      case .loading: loading += 1
      case .loaded(let entry): running += entry.inFlight
      }
    }
    let ids = releasedModels.keys.sorted()
    return WeightStatus(
      released: !ids.isEmpty,
      restoring: ids.contains { pendingRoutes[$0] != nil },
      restores: restoreCount,
      restoreFailures: restoreFailures,
      releasedIDs: ids,
      loading: loading,
      running: running,
      queued: concurrencyWaiters.values.reduce(0) { $0 + $1.count },
      paused: powerHalted
    )
  }

  /// Check all routes before stopping any server. Explicit release includes pinned models.
  public func releaseIdleWeights() -> WeightStatus? {
    guard !Task.isCancelled else { return nil }
    let status = weightStatus()
    guard !Task.isCancelled, !status.paused, status.loading == 0, status.running == 0,
      status.queued == 0,
      draining.isEmpty, pendingRoutes.isEmpty
    else { return nil }
    for (id, state) in routes {
      if case .loaded(let entry) = state { release(id, entry: entry) }
    }
    return weightStatus()
  }

  public func releaseIfIdle(modelID: String, lastUsed: Date) -> Bool {
    guard !Task.isCancelled, !powerHalted, !isDraining(modelID),
      pendingRoutes[modelID] == nil,
      concurrencyWaiters[modelID] == nil, case .loaded(let entry) = routes[modelID],
      entry.inFlight == 0, entry.lastUsed == lastUsed, !entry.loadConfig.isPinned,
      entry.server.isRunning
    else { return false }
    release(modelID, entry: entry)
    return true
  }

  private func release(_ modelID: String, entry: LoadedEntry) {
    releasedModels[modelID] = ReleasedModel(
      kind: entry.kind, config: entry.loadConfig, loadID: entry.loadID)
    unload(modelID: modelID, disposition: .released)
  }

  private func resolvedConfig(_ id: String, kind: RouteKind, requested: ModelLoadConfig?)
    -> ModelLoadConfig
  {
    if let requested { return requested.normalized(for: loadConfigKind(kind)) }
    guard let saved = releasedModels[id], saved.kind == kind else { return .default }
    return saved.config
  }

  private func finishAdmission(_ modelID: String) {
    guard let count = pendingRoutes[modelID] else { return }
    pendingRoutes[modelID] = count == 1 ? nil : count - 1
  }
}

private func positiveLimit(_ value: Int?) -> Int? {
  guard let value, value > 0 else {
    return nil
  }
  return value
}
