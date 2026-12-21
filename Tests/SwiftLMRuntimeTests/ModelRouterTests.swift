//
//  ModelRouterTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import SwiftLMHostProtocol
import SwiftLMTrace
import XCTest
import os

@testable import SwiftLMCore
@testable import SwiftLMRuntime

/// Minimal fake server that records lifecycle calls without spawning a process.
private final class FakeModelServer: ModelServer, @unchecked Sendable {
  let modelID: String
  let sizeBytes: Int64
  let kind: SwiftLMTrace.BackendKind

  private var stopped = false
  private var running = false
  private var spawned = false
  private var throttleLevels: [ThrottleLevel] = []

  var didSpawn: Bool {
    spawned
  }

  var didStop: Bool {
    stopped
  }

  var isRunning: Bool {
    running && !stopped
  }

  var appliedThrottleLevels: [ThrottleLevel] {
    throttleLevels
  }

  init(modelID: String, kind: SwiftLMTrace.BackendKind, sizeBytes: Int64) {
    self.modelID = modelID
    self.kind = kind
    self.sizeBytes = sizeBytes
  }

  func spawn() {
    spawned = true
    running = true
  }

  func waitReady() {}

  func send(_ request: BackendRequest) -> AsyncThrowingStream<BackendFrame, Error> {
    AsyncThrowingStream { continuation in
      continuation.yield(.done(requestID: request.requestID))
      continuation.finish()
    }
  }

  var reportedMemory: BackendStats?

  func stats() -> BackendStats {
    reportedMemory ?? BackendStats(rssBytes: 0, gpuActiveBytes: 0, gpuCacheBytes: 0)
  }

  func applyPowerThrottle(_ level: ThrottleLevel) {
    throttleLevels.append(level)
  }

  func shutdown() {
    stopped = true
    running = false
  }

  func markStoppedExternally() {
    running = false
  }
}

enum TestModelServerError: Error {
  case failed
  case missingQueueState(String)
}

/// A probe that always reports abundant memory and no pressure. Used by tests
/// that exercise routing behavior rather than the headroom guard.
private let abundantMemoryProbe: MemoryProbe = {
  MemoryReading(availableBytes: 1 << 50, underPressure: false)
}

/// Models system memory as a function of the fake servers still running, plus
/// an adjustable external-consumption knob and a pressure flag. Unloading a fake
/// frees its bytes, so the router's re-measure after eviction sees memory
/// recover, exactly as it would against the real system.
private final class MemoryModel: @unchecked Sendable {
  let totalBytes: Int64
  private let lock = NSLock()
  private var servers: [FakeModelServer] = []
  private var externalUsedBytes: Int64 = 0
  private var pressure = false

  init(totalGB: Int64) {
    self.totalBytes = totalGB * 1_073_741_824
  }

  func register(_ server: FakeModelServer) {
    lock.lock()
    servers.append(server)
    lock.unlock()
  }

  func setExternalUsed(gb: Int64) {
    lock.lock()
    externalUsedBytes = gb * 1_073_741_824
    lock.unlock()
  }

  func setUnderPressure(_ value: Bool) {
    lock.lock()
    pressure = value
    lock.unlock()
  }

  func probe() -> MemoryProbe {
    { [self] in
      lock.lock()
      defer { lock.unlock() }
      var used = externalUsedBytes
      for server in servers where server.isRunning {
        used += server.sizeBytes
      }
      return MemoryReading(availableBytes: max(0, totalBytes - used), underPressure: pressure)
    }
  }
}

// MARK: - QueueClock

private final class QueueClock: Sendable {
  private struct Alarm: Sendable {
    let deadline: ContinuousClock.Instant
    let fire: @Sendable () -> Void
  }

  private struct State: Sendable {
    var now = ContinuousClock.now
    var alarms: [UUID: Alarm] = [:]
  }

  private let state = OSAllocatedUnfairLock(initialState: State())

  var timing: ModelRouter.WaitClock {
    ModelRouter.WaitClock(
      now: { self.state.withLock { $0.now } },
      waitForReclaim: { self.advance(by: $0) },
      schedule: { deadline, fire in
        let id = UUID()
        self.state.withLock { $0.alarms[id] = Alarm(deadline: deadline, fire: fire) }
        return { self.state.withLock { $0.alarms[id] = nil } }
      })
  }

  @discardableResult
  func advance(by interval: Duration) -> Int {
    let ready = elapse(by: interval)
    for fire in ready { fire() }
    return ready.count
  }

  func elapse(by interval: Duration) -> [@Sendable () -> Void] {
    state.withLock { current in
      current.now = current.now.advanced(by: interval)
      let due = current.alarms.filter { $0.value.deadline <= current.now }
      for id in due.keys { current.alarms[id] = nil }
      return due.values.map(\.fire)
    }
  }
}

// MARK: - ReclaimGate

private final class ReclaimGate: Sendable {
  private struct State: Sendable {
    // Keep the admission suspended after cancellation until the test releases it.
    var waiters: [CheckedContinuation<Void, Never>]? = []
    var observers: [CheckedContinuation<Void, Never>] = []
    var observing = true

    var started: Bool { waiters?.isEmpty != true }

    mutating func takeObservers() -> [CheckedContinuation<Void, Never>] {
      defer { observers = [] }
      return observers
    }
  }

  private let state = OSAllocatedUnfairLock(initialState: State())

  var started: Bool { state.withLock { $0.started } }

  func wait() async {
    await withCheckedContinuation { continuation in
      let (released, observers) = state.withLock { current in
        let observers = current.takeObservers()
        guard current.waiters != nil else { return (true, observers) }
        current.waiters?.append(continuation)
        return (false, observers)
      }
      for observer in observers { observer.resume() }
      if released { continuation.resume() }
    }
  }

  /// Return once an admission waits here, the gate opens, or observation stops.
  func arrival() async {
    await withCheckedContinuation { continuation in
      let ready = state.withLock { current in
        guard !current.started, current.observing else { return true }
        current.observers.append(continuation)
        return false
      }
      if ready { continuation.resume() }
    }
  }

  func stopObserving() {
    let observers = state.withLock { current in
      current.observing = false
      return current.takeObservers()
    }
    for observer in observers { observer.resume() }
  }

  func release() {
    let (waiting, observers) = state.withLock { current in
      defer { current.waiters = nil }
      return (current.waiters ?? [], current.takeObservers())
    }
    for waiter in waiting + observers { waiter.resume() }
  }
}

final class ModelRouterTests: XCTestCase {
  private let gb: Int64 = 1_073_741_824

  private func makeRouter(
    reserveGB: Int64 = 0,
    model: MemoryModel? = nil,
    requestWaitTimeoutMillis: UInt64 = 200,
    eventSink: @escaping @Sendable (RouterLifecycleEvent) -> Void = { _ in }
  ) -> (ModelRouter, () -> [FakeModelServer]) {
    let created = FakesBox()
    let spawner = makeRecordingSpawner(created: created, memory: model)
    let probe: MemoryProbe = model?.probe() ?? abundantMemoryProbe
    let router = ModelRouter(
      reserveBytes: reserveGB * gb,
      memoryProbe: probe,
      spawner: spawner,
      settleAttempts: 3,
      settleIntervalMillis: 1,
      requestWaitTimeoutMillis: requestWaitTimeoutMillis,
      eventSink: eventSink
    )
    return (router, created.getAll)
  }

  /// Helper to descriptor from a name and size in GB.
  private func desc(_ name: String, _ sizeGB: Int64) -> ModelDescriptor {
    ModelDescriptor(id: name, displayName: name, path: "/tmp/\(name)", sizeBytes: sizeGB * gb)
  }

  private func embeddingDesc(_ name: String, _ sizeGB: Int64) -> ModelDescriptor {
    ModelDescriptor(
      id: name,
      displayName: name,
      path: "/tmp/\(name)",
      sizeBytes: sizeGB * gb,
      kind: .embedding
    )
  }

  func testCacheLookupDoesNotSpawnOrResetIdleTime() async throws {
    let (router, created) = makeRouter()
    let missing = await router.residentChat(modelID: "missing")
    expect(missing == nil) == true
    expect(created().isEmpty) == true
    let server = try await router.routeAndBegin(desc("A", 1))
    await router.requestDone(modelID: "A")
    let before = await router.loadedModelInfos().first
    let selected = await router.residentChat(modelID: "A")
    let after = await router.loadedModelInfos().first
    expect(selected === server) == true
    expect(after?.lastUsed) == before?.lastUsed
    expect(after?.inFlightRequests) == 0
    created()[0].markStoppedExternally()
    let stale = await router.residentChat(modelID: "A")
    expect(stale == nil) == true
  }

  func testMemoryAccountingSeparatesCurrentFootprintAndReloadPeak() async throws {
    let (router, created) = makeRouter()
    let model = desc("observed", 1)
    let config = ModelLoadConfig(contextLength: 128)
    _ = try await router.routeAndBegin(model, loadConfig: config)
    await router.requestDone(modelID: model.id)
    let initial = await router.snapshot()
    expect(initial.allocatedBytes) == gb
    expect(initial.loaded.first?.memory) == nil

    let server = try XCTUnwrap(created().first)
    server.reportedMemory = BackendStats(
      rssBytes: 2 * gb,
      gpuActiveBytes: 2 * gb,
      gpuCacheBytes: gb,
      allocator: .init(peakBytes: 6 * gb, loadPeakBytes: 4 * gb, limitBytes: 8 * gb))
    let live = await router.snapshot()
    expect(live.allocatedBytes) == 3 * gb
    expect(live.loaded.first?.memory?.allocator?.loadPeakBytes) == 4 * gb
    expect(live.loaded.first?.sizeBytes) == 3 * gb
    await router.unload(modelID: model.id)
    let observed = await router.reservationBytes(for: model, config: config)
    let changed = await router.reservationBytes(for: model, config: .default)
    let replaced = await router.reservationBytes(for: desc("observed", 2), config: config)
    expect(observed) == 6 * gb
    expect(changed) == gb
    expect(replaced) == 2 * gb
  }

  func testMeasuredPeakControlsMatchingReloadAdmission() async throws {
    let reserveGB: Int64 = 20
    let peakGB: Int64 = 6
    let externalUseGB: Int64 = 2
    let totalGB = reserveGB + peakGB
    let peakBytes = peakGB * gb
    let memory = MemoryModel(totalGB: totalGB)
    let (router, created) = makeRouter(
      reserveGB: reserveGB, model: memory, requestWaitTimeoutMillis: 0)
    let model = desc("observed-reload", 1)
    let config = ModelLoadConfig(chat: ChatLoadOptions(kvFormat: .bf16))

    _ = try await router.routeAndBegin(model, loadConfig: config)
    let firstServer = try XCTUnwrap(created().first)
    firstServer.reportedMemory = BackendStats(
      rssBytes: model.sizeBytes,
      gpuActiveBytes: 0,
      gpuCacheBytes: 0,
      allocator: .init(peakBytes: peakBytes, loadPeakBytes: peakBytes, limitBytes: peakBytes))
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)

    memory.setExternalUsed(gb: externalUseGB)
    do {
      _ = try await router.routeAndBegin(model, loadConfig: config)
      fail("The matching reload must reserve the measured peak.")
    } catch let error as ModelRouter.RouteError {
      expect(error)
        == .insufficientHeadroom(
          modelID: model.id, needing: peakBytes, availableBytes: (totalGB - externalUseGB) * gb)
    }
    expect(created().count) == 1

    let alternatePrecision = ModelLoadConfig(chat: ChatLoadOptions(kvFormat: .int8))
    _ = try await router.routeAndBegin(model, loadConfig: alternatePrecision)
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)
    let replacement = desc(model.id, 3)
    _ = try await router.routeAndBegin(replacement, loadConfig: config)
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)

    memory.setExternalUsed(gb: 0)
    _ = try await router.routeAndBegin(model, loadConfig: config)
    expect(created().count) == 4
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)
  }

  func testMeasuredPeakExcludesSameSizeCheckpointReplacement() async throws {
    let fileManager = FileManager.default
    let directory = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { expect { try fileManager.removeItem(at: directory) }.toNot(throwError()) }
    let weights = directory.appendingPathComponent("model.safetensors")
    try Data("{}".utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data("old".utf8).write(to: weights)
    try await verifyMeasuredPeakAfterReplacement(
      originalID: directory.path, weights: weights, replacement: Data("new".utf8))
  }

  func testMeasuredPeakExcludesSameSizeGGUFReplacement() async throws {
    let fileManager = FileManager.default
    let directory = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { expect { try fileManager.removeItem(at: directory) }.toNot(throwError()) }
    let weights = directory.appendingPathComponent("text.gguf")
    try ChatMemoryFixtures.qwen2GGUF(weight: 0).write(to: weights)
    try await verifyMeasuredPeakAfterReplacement(
      originalID: weights.deletingPathExtension().lastPathComponent,
      weights: weights,
      replacement: ChatMemoryFixtures.qwen2GGUF(weight: 1))
  }

  func testMeasuredPeakExcludesSameSizeGGUFShardReplacement() async throws {
    let fileManager = FileManager.default
    let directory = fileManager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fileManager.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { expect { try fileManager.removeItem(at: directory) }.toNot(throwError()) }
    let firstShard = directory.appendingPathComponent("text-00001-of-00002.gguf")
    let secondShard = directory.appendingPathComponent("text-00002-of-00002.gguf")
    try ChatMemoryFixtures.qwen2GGUF(weight: 0, part: .first).write(to: firstShard)
    try ChatMemoryFixtures.qwen2GGUF(weight: 0, part: .second).write(to: secondShard)
    try await verifyMeasuredPeakAfterReplacement(
      originalID: firstShard.deletingPathExtension().lastPathComponent,
      weights: secondShard,
      replacement: ChatMemoryFixtures.qwen2GGUF(weight: 1, part: .second))
  }

  private func verifyMeasuredPeakAfterReplacement(
    originalID: String, weights: URL, replacement replacementBytes: Data
  ) async throws {
    let fileManager = FileManager.default
    let modifiedAt = Date(timeIntervalSince1970: 0)
    try fileManager.setAttributes([.modificationDate: modifiedAt], ofItemAtPath: weights.path)
    let directory = weights.deletingLastPathComponent()
    var index = ModelCatalog.Index(catalog: ModelCatalog(roots: [directory.path]))
    let model = try XCTUnwrap(index.resolve(id: originalID))
    let reserveGB: Int64 = 20
    let totalGB: Int64 = 21
    let peakBytes = (totalGB - reserveGB + 1) * gb
    let memory = MemoryModel(totalGB: totalGB)
    let (router, created) = makeRouter(
      reserveGB: reserveGB, model: memory, requestWaitTimeoutMillis: 0)

    _ = try await router.routeAndBegin(model)
    let firstServer = try XCTUnwrap(created().first)
    firstServer.reportedMemory = BackendStats(
      rssBytes: model.sizeBytes,
      gpuActiveBytes: 0,
      gpuCacheBytes: 0,
      allocator: .init(peakBytes: peakBytes, loadPeakBytes: peakBytes, limitBytes: peakBytes))
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)
    let unchanged = try XCTUnwrap(index.resolve(id: model.id))
    let unchangedReservation = await router.reservationBytes(for: unchanged, config: .default)
    expect(unchangedReservation) == peakBytes

    let originalFileSize = try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize
    expect(originalFileSize) == replacementBytes.count
    try replacementBytes.write(to: weights, options: .atomic)
    try fileManager.setAttributes([.modificationDate: modifiedAt], ofItemAtPath: weights.path)
    let replacement = try XCTUnwrap(index.resolve(id: model.id))
    expect(replacement.path) == model.path
    expect(replacement.sizeBytes) == model.sizeBytes
    _ = try await router.routeAndBegin(replacement)
    expect(created().count) == 2
    await router.requestDone(modelID: model.id)
    await router.unload(modelID: model.id)
  }

  func testWeightReleaseChecksEveryRouteBeforeStoppingPinnedOrIdleServers() async throws {
    let events = RouterEventsBox()
    let (router, created) = makeRouter { events.append($0) }
    let empty = await router.releaseIdleWeights()
    expect(empty?.released) == false
    let pinned = ModelLoadConfig(identifier: "alias", pinned: true)
    _ = try await router.routeAndBegin(desc("A", 1), loadConfig: pinned)
    await router.requestDone(modelID: "A")
    let last = await router.loadedModelInfos().first?.lastUsed
    let expired = await router.releaseIfIdle(modelID: "A", lastUsed: try XCTUnwrap(last))
    expect(expired) == false
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("B", 1))
    let active = await router.releaseIdleWeights()
    expect(active == nil) == true
    expect(created().allSatisfy(\.isRunning)) == true
    await router.embeddingRequestDone(modelID: "B")
    await router.applyPowerThrottle(.hard)
    let paused = await router.releaseIdleWeights()
    expect(paused == nil) == true
    await router.applyPowerThrottle(.none)
    let cancelled = await Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return await router.releaseIdleWeights()
    }.value
    expect(cancelled == nil) == true
    expect(created().allSatisfy(\.isRunning)) == true
    let released = await router.releaseIdleWeights()
    expect(released?.releasedIDs) == ["A", "B"]
    expect(created().allSatisfy(\.didStop)) == true
    expect(events.getAll()).to(contain(.modelReleased(modelID: "A", kind: .chat)))
    await router.unload(modelID: "A")
    let after = await router.weightStatus()
    expect(after.releasedIDs) == ["B"]
    _ = try await router.routeAndBegin(desc("A", 1))
    let fresh = await router.loadedModelInfos().first
    expect(fresh?.loadConfig) == ModelLoadConfig.default
  }

  func testIdleReleaseRejectsStaleTimestampAndRestoresSettings() async throws {
    let (router, _) = makeRouter()
    let model = desc("A", 1)
    let estimate = try chatEstimate(for: model)
    let config = ModelLoadConfig(
      identifier: "alias",
      contextLength: 512,
      ttlSeconds: 30,
      chat: ChatLoadOptions(draftModel: "/draft", promptCacheEntries: 2, memoryLimitMB: 4_096),
      draftBytes: gb,
      memoryEstimate: estimate
    )
    _ = try await router.routeAndBegin(model, loadConfig: config)
    await router.requestDone(modelID: model.id)
    let info = await router.loadedModelInfos().first
    let last = try XCTUnwrap(info?.lastUsed)
    let stale = await router.releaseIfIdle(modelID: model.id, lastUsed: last.addingTimeInterval(-1))
    expect(stale) == false
    let released = await router.releaseIfIdle(modelID: model.id, lastUsed: last)
    expect(released) == true
    _ = try await router.routeAndBegin(model)
    let restored = await router.loadedModelInfos().first
    expect(restored?.loadConfig) == config
    let status = await router.weightStatus()
    expect(status.restores) == 1
    expect(status.released) == false
  }

  func testSharedRestoreBlocksReleaseAndCountsOneSpawn() async throws {
    let model = desc("A", 1)
    let original = FakeModelServer(modelID: "A", kind: .chat, sizeBytes: gb)
    let gate = DelayedModelServerSpawner(
      server: FakeModelServer(modelID: "A", kind: .chat, sizeBytes: gb))
    let spawn = gate.makeSpawner()
    let spawner: ModelServerSpawner = { target, kind, config in
      if original.didSpawn { return try await spawn(target, kind, config) }
      original.spawn()
      return original
    }
    let router = ModelRouter(reserveBytes: 0, memoryProbe: abundantMemoryProbe, spawner: spawner)
    let pinned = ModelLoadConfig(identifier: "fixed", pinned: true)
    _ = try await router.routeAndBegin(model, loadConfig: pinned)
    await router.requestDone(modelID: model.id)
    _ = await router.releaseIdleWeights()
    async let first = router.routeAndBegin(model)
    await gate.waitUntilStarted()
    let loading = await router.weightStatus()
    expect(loading.restoring) == true
    expect(loading.loading) == 1
    let result = await router.releaseIdleWeights()
    expect(result == nil) == true
    async let second = router.routeAndBegin(model)
    await gate.release()
    let servers = try await [first, second]
    expect(servers[0] === servers[1]) == true
    let status = await router.weightStatus()
    expect(status.restores) == 1
    expect(status.running) == 2
    let restored = await router.loadedModelInfos().first
    expect(restored?.loadConfig) == pinned
  }

  func testFailedRestoreRetainsConfigurationUntilRetry() async throws {
    let model = desc("A", 1)
    let original = FakeModelServer(modelID: "A", kind: .chat, sizeBytes: gb)
    let retry = RetryModelServerSpawner(
      server: FakeModelServer(modelID: "A", kind: .chat, sizeBytes: gb))
    let spawn = retry.makeSpawner()
    let spawner: ModelServerSpawner = { target, kind, config in
      if original.didSpawn { return try await spawn(target, kind, config) }
      original.spawn()
      return original
    }
    let router = ModelRouter(reserveBytes: 0, memoryProbe: abundantMemoryProbe, spawner: spawner)
    let config = ModelLoadConfig(identifier: "alias", ttlSeconds: 90)
    _ = try await router.routeAndBegin(model, loadConfig: config)
    await router.requestDone(modelID: model.id)
    _ = await router.releaseIdleWeights()
    do {
      _ = try await router.routeAndBegin(model)
      fail("The first restore should fail.")
    } catch let failure as ModelRouter.RouteError {
      guard case .backendLaunchFailed = failure else { throw failure }
    }
    let failed = await router.weightStatus()
    expect(failed.restoreFailures) == 1
    expect(failed.restores) == 0
    expect(failed.releasedIDs) == ["A"]
    _ = try await router.routeAndBegin(model)
    let restored = await router.loadedModelInfos().first
    expect(restored?.loadConfig) == config
    let status = await router.weightStatus()
    expect(status.restores) == 1
    expect(status.restoreFailures) == 1
  }

  func testFirstRouteSpawnsServer() async throws {
    let (router, created) = makeRouter()
    let server = try await router.routeAndBegin(desc("A", 20))
    expect(server.modelID) == "A"
    expect(created().count) == 1
    expect(created().first?.didSpawn ?? false) == true
  }

  func testRepeatedRouteReusesServer() async throws {
    let (router, created) = makeRouter()
    _ = try await router.routeAndBegin(desc("A", 20))
    _ = try await router.routeAndBegin(desc("A", 20))
    _ = try await router.routeAndBegin(desc("A", 20))
    expect(created().count) == 1
  }

  func testRepeatedRoutePrunesStoppedServer() async throws {
    let (router, created) = makeRouter()
    let first = try await router.routeAndBegin(desc("A", 20))
    await router.requestDone(modelID: "A")
    created()[0].markStoppedExternally()

    let second = try await router.routeAndBegin(desc("A", 20))

    expect(first !== second) == true
    expect(created().count) == 2
  }

  func testSecondModelSpawnsSecondServer() async throws {
    let (router, created) = makeRouter()
    let a = try await router.routeAndBegin(desc("A", 20))
    let b = try await router.routeAndBegin(desc("B", 20))
    expect(a === b) == false
    expect(created().count) == 2
  }

  func testAdmitsWhenMemorySafe() async throws {
    let memory = MemoryModel(totalGB: 100)
    let (router, created) = makeRouter(reserveGB: 20, model: memory)
    _ = try await router.routeAndBegin(desc("A", 40))
    expect(created().count) == 1
    expect(created()[0].didStop) == false
  }

  func testWhisperReservationBlocksConcurrentLoadsUntilTheHostExits() async throws {
    let (router, _) = makeRouter(reserveGB: 1, model: MemoryModel(totalGB: 4))
    let size = 2 * gb
    do {
      try await router.withTranscriptionReservation(modelID: "whisper", bytes: size) {
        let available = await router.canLoad(needing: size)
        expect(available) == false
        try await router.withTranscriptionReservation(modelID: "second", bytes: size) {
          fail("The broker admitted both recordings against the same memory.")
        }
      }
      fail("The second reservation must preserve the broker reserve.")
    } catch let error as ModelRouter.RouteError {
      guard case .insufficientHeadroom(let id, _, _) = error else { throw error }
      expect(id) == "second"
      let available = await router.canLoad(needing: size)
      expect(available) == true
    }
    do {
      try await router.withTranscriptionReservation(modelID: "cancelled", bytes: size) {
        throw CancellationError()
      }
      fail("The broker did not propagate cancellation.")
    } catch {
      guard error is CancellationError else { throw error }
      let available = await router.canLoad(needing: size)
      expect(available) == true
    }
  }

  func testEvictsOldestIdleWhenHeadroomExceeded() async throws {
    let memory = MemoryModel(totalGB: 80)
    let (router, created) = makeRouter(reserveGB: 0, model: memory)
    let a = try await router.routeAndBegin(desc("A", 40))
    await router.requestDone(modelID: "A")
    let b = try await router.routeAndBegin(desc("B", 30))
    await router.requestDone(modelID: "B")
    let c = try await router.routeAndBegin(desc("C", 40))
    await router.requestDone(modelID: "C")
    expect(created().count) == 3
    expect(created()[0].didStop) == true
    expect(created()[1].didStop) == false
    expect(created()[2].didStop) == false
    _ = a
    _ = b
    _ = c
  }

  func testAdmitsAfterEvictingIdleModelWhenMemoryRecovers() async throws {
    let memory = MemoryModel(totalGB: 60)
    let (router, created) = makeRouter(reserveGB: 20, model: memory)
    _ = try await router.routeAndBegin(desc("A", 30))
    await router.requestDone(modelID: "A")
    _ = try await router.routeAndBegin(desc("B", 30))
    expect(created().count) == 2
    expect(created()[0].didStop) == true
    expect(created()[1].didStop) == false
  }

  private func chatEstimate(for model: ModelDescriptor) throws -> ChatMemoryEstimate {
    let metadata = Data(
      """
      {"model_type":"qwen2","hidden_size":64,"intermediate_size":128,
       "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
       "vocab_size":288,"torch_dtype":"float16"}
      """.utf8)
    return try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: model.sizeBytes, contextLength: 512)
  }

  func testCacheReservationCanRejectWeightsThatFit() async throws {
    let target = desc("tiny", 1)
    let estimate = try chatEstimate(for: target)
    let config = ModelLoadConfig(contextLength: 512, memoryEstimate: estimate)
    let (router, created) = makeRouter(model: MemoryModel(totalGB: 1))
    await router.setQueueTimeoutNanos(0)
    do {
      _ = try await router.routeAndBegin(target, loadConfig: config)
      fail("The router admitted a cache that exceeds available memory.")
    } catch let error as ModelRouter.RouteError {
      guard case .insufficientHeadroom(_, let needing, _) = error else { throw error }
      expect(needing) == estimate.totalBytes
    }
    expect(created().isEmpty) == true
  }

  func testAutomaticChatEstimateRejectsWeightsThatFitWithoutTheCache() async throws {
    let target = desc("tiny", 1)
    let estimate = try chatEstimate(for: target)
    let created = FakesBox()
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: MemoryModel(totalGB: 1).probe(),
      automaticChatEstimate: { _ in estimate },
      spawner: makeRecordingSpawner(created: created),
      requestWaitTimeoutMillis: 0
    )
    do {
      _ = try await router.routeAndBegin(target)
      fail("The router admitted an automatic chat load without reserving its cache.")
    } catch let error as ModelRouter.RouteError {
      guard case .insufficientHeadroom(_, let needing, _) = error else { throw error }
      expect(needing) == estimate.totalBytes
    }
    expect(created.getAll()).to(beEmpty())
  }

  func testAutomaticChatEstimatePersistsAcrossReuseAndWeightRelease() async throws {
    let model = desc("tiny", 1)
    let estimate = try chatEstimate(for: model)
    let requests = OSAllocatedUnfairLock(initialState: [String]())
    let configs = OSAllocatedUnfairLock(initialState: [ModelLoadConfig]())
    let spawn = makeRecordingSpawner()
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      automaticChatEstimate: { target in
        requests.withLock { $0.append(target.id) }
        return estimate
      },
      spawner: { target, kind, config in
        configs.withLock { $0.append(config) }
        return try await spawn(target, kind, config)
      }
    )
    let first = try await router.routeAndBegin(model)
    let second = try await router.routeAndBegin(model)
    expect(second === first) == true
    await router.requestDone(modelID: model.id)
    await router.requestDone(modelID: model.id)
    let released = await router.releaseIdleWeights()
    expect(released?.releasedIDs) == [model.id]
    _ = try await router.routeAndBegin(model)
    let restored = await router.loadedModelInfos().first
    let expected = ModelLoadConfig(memoryEstimate: estimate)
    expect(restored?.loadConfig) == expected
    expect(configs.withLock { $0 }) == [expected, expected]
    expect(requests.withLock { $0 }) == [model.id]
  }

  func testExplicitAndReleasedSettingsSkipAutomaticChatEstimation() async throws {
    let model = desc("configured", 1)
    let config = ModelLoadConfig(contextLength: 512, pinned: true)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      automaticChatEstimate: { _ in throw TestModelServerError.failed },
      spawner: makeRecordingSpawner()
    )
    _ = try await router.routeAndBegin(model, loadConfig: config)
    await router.requestDone(modelID: model.id)
    _ = await router.releaseIdleWeights()
    _ = try await router.routeAndBegin(model)
    let restored = await router.loadedModelInfos().first
    expect(restored?.loadConfig) == config
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embedding", 1))
    _ = try await router.routeVideoAndBegin(desc("video", 1))
    do {
      _ = try await router.routeAndBegin(desc("automatic", 1))
      fail("The router ignored an automatic chat estimation error.")
    } catch {
      guard case TestModelServerError.failed = error else { throw error }
      let entries = await router.loadedModelInfos()
      expect(entries.count) == 3
    }
  }

  func testRefusesWhenEvictingAllIdleStillInsufficient() async throws {
    let memory = MemoryModel(totalGB: 60)
    let (router, created) = makeRouter(reserveGB: 20, model: memory)
    // A stays busy because no requestDone call releases it, so it can never be
    // evicted.
    _ = try await router.routeAndBegin(desc("A", 40))
    do {
      _ = try await expiredRoute(router, model: desc("B", 30)).get()
      fail("expected insufficientHeadroom")
    } catch let err as ModelRouter.RouteError {
      guard case .insufficientHeadroom = err else {
        fail("expected insufficientHeadroom, got \(err)")
        return
      }
    }
    expect(created()[0].didStop) == false
  }

  func testPressureForcesEvictionEvenWhenBytesFine() async throws {
    let memory = MemoryModel(totalGB: 200)
    let (router, created) = makeRouter(reserveGB: 20, model: memory)
    _ = try await router.routeAndBegin(desc("A", 30))
    await router.requestDone(modelID: "A")
    // Byte count alone leaves plenty of room, but the system reports pressure.
    memory.setUnderPressure(true)
    _ = try await router.routeAndBegin(desc("B", 10))
    expect(created()[0].didStop) == true
    expect(created()[1].didStop) == false
  }

  func testEnforceHeadroomFreesIdleUnderExternalPressure() async throws {
    let memory = MemoryModel(totalGB: 100)
    let (router, created) = makeRouter(reserveGB: 20, model: memory)
    _ = try await router.routeAndBegin(desc("A", 30))
    await router.requestDone(modelID: "A")
    // An external process consumes memory after A was admitted, dropping free
    // memory below the reserve with no load event to trigger the check.
    memory.setExternalUsed(gb: 70)
    await router.enforceHeadroom()
    expect(created()[0].didStop) == true
  }

  func testThrowsWhenCannotFit() async throws {
    let memory = MemoryModel(totalGB: 20)
    let (router, _) = makeRouter(reserveGB: 0, model: memory)
    do {
      _ = try await expiredRoute(router, model: desc("Huge", 50)).get()
      fail("expected error")
    } catch let err as ModelRouter.RouteError {
      if case .insufficientHeadroom = err {
        return
      }
      fail("expected insufficientHeadroom, got \(err)")
    }
  }

  func testShutdownAllStopsEveryServer() async throws {
    let (router, created) = makeRouter()
    _ = try await router.routeAndBegin(desc("A", 10))
    _ = try await router.routeAndBegin(desc("B", 10))
    await router.requestDone(modelID: "A")
    await router.requestDone(modelID: "B")
    await router.shutdownAll()
    expect(created().allSatisfy(\.didStop)) == true
  }

  func testUnloadAllIncludesPendingAndReleasedModelsAndStopsLateStartup() async throws {
    let model = desc("pending", 1)
    let original = FakeModelServer(modelID: model.id, kind: .chat, sizeBytes: gb)
    let gate = DelayedModelServerSpawner(server: original)
    let delayed = gate.makeSpawner()
    let immediate = makeRecordingSpawner()
    let spawner: ModelServerSpawner = { target, kind, config in
      if target.id == model.id, await gate.spawnCount() == 0 {
        return try await delayed(target, kind, config)
      }
      return try await immediate(target, kind, config)
    }
    let router = ModelRouter(reserveBytes: 0, memoryProbe: abundantMemoryProbe, spawner: spawner)
    _ = try await router.routeAndBegin(desc("released", 1))
    await router.requestDone(modelID: "released")
    _ = await router.releaseIdleWeights()
    let active = try await router.routeAndBegin(desc("active", 1))
    let config = clusterConfig
    async let pending = router.routeAndBegin(model, loadConfig: config)
    await gate.waitUntilStarted()
    let ids = await router.shutdownAll()
    expect(ids) == ["active", "pending", "released"]
    expect(active.isRunning) == false
    let status = await router.weightStatus()
    expect(status.loading) == 0
    expect(status.releasedIDs).to(beEmpty())

    // Simulate an old host that completes startup after a new load of the same model.
    let replacement: ModelServer
    do {
      replacement = try await router.routeAndBegin(model)
    } catch {
      await gate.release()
      throw error
    }
    await gate.release()
    do {
      _ = try await pending
      fail("A canceled load must not return a host.")
    } catch let failure as ModelRouter.RouteError {
      guard failure == .queueDrained(modelID: model.id) else { throw failure }
    }
    expect(original.didStop) == true
    expect(replacement.isRunning) == true
    let loaded = await router.loadedModelInfos()
    expect(loaded.map(\.modelID)) == [model.id]
    await router.requestDone(modelID: model.id)
  }

  func testUnloadAllowsNextServerToLoad() async throws {
    let (router, created) = makeRouter()
    _ = try await router.routeAndBegin(desc("A", 10))
    await router.requestDone(modelID: "A")
    await router.unload(modelID: "A")
    _ = try await router.routeAndBegin(desc("B", 10))
    expect(created().count) == 2
    expect(created()[0].didStop) == true
    expect(created()[1].didStop) == false
  }

  func testRouterPublishesTypedLifecycleEvents() async throws {
    let events = RouterEventsBox()
    let (router, _) = makeRouter { event in
      events.append(event)
    }

    _ = try await router.routeAndBegin(desc("A", 10))
    await router.requestDone(modelID: "A")
    await router.unload(modelID: "A")

    expect(events.getAll()) == [
      .modelSpawned(modelID: "A", kind: .chat),
      .modelUnloaded(modelID: "A", kind: .chat),
    ]
  }

  func testHeadroomEvictionPublishesModelEvictedLifecycleEvent() async throws {
    let events = RouterEventsBox()
    let memory = MemoryModel(totalGB: 80)
    let (router, created) = makeRouter(
      reserveGB: 0, model: memory
    ) { event in
      events.append(event)
    }

    _ = try await router.routeAndBegin(desc("A", 40))
    await router.requestDone(modelID: "A")
    _ = try await router.routeAndBegin(desc("B", 30))
    await router.requestDone(modelID: "B")
    _ = try await router.routeAndBegin(desc("C", 40))

    expect(created()[0].didStop) == true
    expect(events.getAll()) == [
      .modelSpawned(modelID: "A", kind: .chat),
      .modelSpawned(modelID: "B", kind: .chat),
      .modelEvicted(modelID: "A", kind: .chat),
      .modelSpawned(modelID: "C", kind: .chat),
    ]
  }

  func testHeadroomEvictionPublishesEmbeddingEvictedLifecycleEvent() async throws {
    let events = RouterEventsBox()
    let memory = MemoryModel(totalGB: 80)
    let embeddingModel = embeddingDesc("embed", 40)
    let spawner = makeRecordingSpawner(memory: memory)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: memory.probe(),
      spawner: spawner,
      settleAttempts: 3,
      settleIntervalMillis: 1
    ) { event in
      events.append(event)
    }

    _ = try await router.routeEmbeddingAndBegin(embeddingModel)
    await router.embeddingRequestDone(modelID: embeddingModel.id)
    _ = try await router.routeAndBegin(desc("chat", 50))

    let snapshot = await router.snapshot()
    expect(snapshot.loaded.map(\.modelID)) == ["chat"]
    expect(events.getAll()) == [
      .modelSpawned(modelID: "embed", kind: .embedding),
      .modelEvicted(modelID: "embed", kind: .embedding),
      .modelSpawned(modelID: "chat", kind: .chat),
    ]
  }

  func testBrokerEventMapsRouterEvictionsToModelEvictedKind() {
    let modelEvent = BrokerEvent(routerEvent: .modelEvicted(modelID: "A", kind: .chat))
    expect(modelEvent.kind) == .modelEvicted
    expect(modelEvent.model) == "A"
    expect(modelEvent.message) == "evicted chat model=A"

    let embeddingEvent = BrokerEvent(
      routerEvent: .modelEvicted(modelID: "embed", kind: .embedding))
    expect(embeddingEvent.kind) == .modelEvicted
    expect(embeddingEvent.model) == "embed"
    expect(embeddingEvent.message) == "evicted embedding model=embed"
  }

  // MARK: - Preemption and priority

  private func makePreemptRouter(
    totalGB: Int64,
    preemptCooldownMillis: UInt64,
    events: RouterEventsBox? = nil
  ) -> (ModelRouter, FakesBox) {
    let memory = MemoryModel(totalGB: totalGB)
    let created = FakesBox()
    let spawner = makeRecordingSpawner(created: created, memory: memory)
    let sink: @Sendable (RouterLifecycleEvent) -> Void = { event in events?.append(event) }
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: memory.probe(),
      spawner: spawner,
      settleAttempts: 5,
      settleIntervalMillis: 1,
      preemptCooldownMillis: preemptCooldownMillis,
      requestWaitTimeoutMillis: 200,
      eventSink: sink
    )
    return (router, created)
  }

  func testHigherPriorityLoadForceEvictsBusyEmbeddingAfterDrainWindow() async throws {
    let events = RouterEventsBox()
    let (router, created) = makePreemptRouter(
      totalGB: 80, preemptCooldownMillis: 60_000, events: events)

    await router.setWaitClock(QueueClock().timing)
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
    _ = try await router.routeAndBegin(desc("chat", 50))

    let snap = await router.snapshot()
    expect(snap.loaded.map(\.modelID)) == ["chat"]
    expect(created.getAll()[0].didStop) == true
    expect(events.getAll()) == [
      .modelSpawned(modelID: "embed", kind: .embedding),
      .modelPreempted(modelID: "embed", kind: .embedding),
      .modelSpawned(modelID: "chat", kind: .chat),
    ]
  }

  func testPreemptionReclaimsBusyModelWhenRequestCompletesDuringDrain() async throws {
    let events = RouterEventsBox()
    let (router, _) = makePreemptRouter(
      totalGB: 80, preemptCooldownMillis: 60_000, events: events)

    let chatModel = desc("chat", 50)
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
    let gate = ReclaimGate()
    var clock = QueueClock().timing
    clock.waitForReclaim = { _ in await gate.wait() }
    await router.setWaitClock(clock)
    let chat = Task { try await router.routeAndBegin(chatModel) }
    defer {
      gate.release()
      chat.cancel()
    }
    try await waitForGate("embedding draining", gate, admission: chat, router: router)
    await router.embeddingRequestDone(modelID: "embed")
    gate.release()
    _ = try await chat.value

    let snap = await router.snapshot()
    expect(snap.loaded.map(\.modelID)) == ["chat"]
    expect(events.getAll()) == [
      .modelSpawned(modelID: "embed", kind: .embedding),
      .modelPreempted(modelID: "embed", kind: .embedding),
      .modelSpawned(modelID: "chat", kind: .chat),
    ]
  }

  func testCancelingDrainRestoresTheBusyEmbeddingAndItsQueuedRequest() async throws {
    let (router, created) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)
    let gate = ReclaimGate()
    var clock = QueueClock().timing
    clock.waitForReclaim = { _ in await gate.wait() }
    await router.setWaitClock(clock)
    let embedding = embeddingDesc("embed", 40)
    let resident = try await router.routeEmbeddingAndBegin(embedding)
    let model = desc("chat", 50)
    let chat = Task { try await router.routeAndBegin(model) }
    defer {
      chat.cancel()
      gate.release()
    }
    try await waitForGate("chat waiting for reclaim", gate, admission: chat, router: router)
    let retry = Task { try await router.routeEmbeddingAndBegin(embedding) }
    defer { retry.cancel() }
    try await waitForQueued(1, router: router)
    chat.cancel()
    gate.release()
    guard case .failure(is CancellationError) = await chat.result else {
      fail("The router did not cancel the admission during reclaim.")
      return
    }
    try await waitForQueued(0, router: router)
    let admitted = try await retry.value
    expect(admitted === resident) == true
    expect(created.getAll().map(\.modelID)) == ["embed"]
    expect(created.getAll().first?.didStop) == false
    await router.embeddingRequestDone(modelID: embedding.id)
    await router.embeddingRequestDone(modelID: embedding.id)
  }

  func testVictimCanFinishBeforeTheCanceledAdmissionResumes() async throws {
    let (router, created) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)
    let gate = ReclaimGate()
    var clock = QueueClock().timing
    clock.waitForReclaim = { _ in await gate.wait() }
    await router.setWaitClock(clock)
    let embedding = embeddingDesc("embed", 40)
    let resident = try await router.routeEmbeddingAndBegin(embedding)
    let model = desc("chat", 50)
    let chat = Task { try await router.routeAndBegin(model) }
    defer {
      chat.cancel()
      gate.release()
    }
    try await waitForGate("chat waiting for reclaim", gate, admission: chat, router: router)
    chat.cancel()
    await router.embeddingRequestDone(modelID: embedding.id)
    expect(created.getAll().first?.didStop) == false
    gate.release()
    guard case .failure(is CancellationError) = await chat.result else {
      fail("The canceled admission did not return CancellationError.")
      return
    }
    let reused = try await router.routeEmbeddingAndBegin(embedding)
    expect(reused === resident) == true
    await router.embeddingRequestDone(modelID: embedding.id)
  }

  func testHardThrottleStopsReclaimBeforeEvictionOrLaunch() async throws {
    for finishEmbedding in [false, true] {
      let (router, created) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)
      let gate = ReclaimGate()
      var clock = QueueClock().timing
      clock.waitForReclaim = { _ in await gate.wait() }
      await router.setWaitClock(clock)
      _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
      let model = desc("chat", 50)
      let chat = Task { try await router.routeAndBegin(model) }
      defer {
        chat.cancel()
        gate.release()
      }
      try await waitForGate("chat waiting for reclaim", gate, admission: chat, router: router)
      await router.applyPowerThrottle(.hard, haltReason: "low_power_mode")
      if finishEmbedding {
        await router.embeddingRequestDone(modelID: "embed")
        await router.applyPowerThrottle(.none)
      }
      gate.release()
      guard case .failure(let error as ModelRouter.RouteError) = await chat.result else {
        fail("The router continued the admission after a hard throttle.")
        return
      }
      expect(error) == .powerPaused(reason: "low_power_mode")
      expect(created.getAll().map(\.modelID)) == ["embed"]
      expect(created.getAll().first?.didStop) == false
      if !finishEmbedding { await router.embeddingRequestDone(modelID: "embed") }
    }
  }

  func testCancelingOneDrainKeepsTheOtherAdmissionWaitingForTheSameVictim() async throws {
    let (router, created) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)
    let first = ReclaimGate()
    let second = ReclaimGate()
    var clock = QueueClock().timing
    clock.waitForReclaim = { _ in
      if first.started {
        await second.wait()
      } else {
        await first.wait()
      }
    }
    await router.setWaitClock(clock)
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
    let firstModel = desc("first", 50)
    let secondModel = desc("second", 50)
    let canceled = Task { try await router.routeAndBegin(firstModel) }
    defer {
      canceled.cancel()
      first.release()
    }
    try await waitForGate("first drain started", first, admission: canceled, router: router)
    let continuing = Task { try await router.routeAndBegin(secondModel) }
    defer {
      continuing.cancel()
      second.release()
    }
    try await waitForGate("second drain started", second, admission: continuing, router: router)
    canceled.cancel()
    first.release()
    guard case .failure(is CancellationError) = await canceled.result else {
      fail("The first admission did not cancel.")
      return
    }
    expect(created.getAll().first?.didStop) == false
    await router.embeddingRequestDone(modelID: "embed")
    guard created.getAll().first?.didStop == true else {
      fail("The second admission lost its drain when the first canceled.")
      return
    }
    second.release()
    _ = try await continuing.value
    expect(created.getAll().map(\.modelID)) == ["embed", "second"]
    await router.requestDone(modelID: secondModel.id)
  }

  func testOverlappingDrainsRespectPendingLoadReservations() async throws {
    let memory = MemoryModel(totalGB: 80)
    let probe = memory.probe()
    let first = ReclaimGate()
    let second = ReclaimGate()
    let loading = ReclaimGate()
    let spawner = makeRecordingSpawner(memory: memory)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: probe,
      spawner: { model, kind, config in
        if model.id == "first" { await loading.wait() }
        return try await spawner(model, kind, config)
      },
      settleAttempts: 1)
    var clock = QueueClock().timing
    clock.waitForReclaim = { _ in
      if first.started {
        await second.wait()
      } else {
        await first.wait()
      }
    }
    await router.setWaitClock(clock)
    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
    let firstModel = desc("first", 50)
    let secondModel = desc("second", 50)
    let earlier = Task { try await router.routeAndBegin(firstModel) }
    defer {
      earlier.cancel()
      first.release()
      loading.release()
    }
    try await waitForGate("first drain started", first, admission: earlier, router: router)
    let later = Task { try await router.routeAndBegin(secondModel) }
    defer {
      later.cancel()
      second.release()
    }
    try await waitForGate("second drain started", second, admission: later, router: router)
    first.release()
    try await waitForGate("first model loading", loading, admission: earlier, router: router)
    second.release()
    try await waitForQueued(1, router: router)
    let status = await router.weightStatus()
    expect(status.loading) == 1
    expect(probe().availableBytes) == 80 * gb
    loading.release()
    _ = try await earlier.value
    expect(probe().availableBytes) == 30 * gb
    await router.unload(modelID: firstModel.id)
    _ = try await later.value
    await router.requestDone(modelID: secondModel.id)
  }

  func testReloadCooldownRefusesPreemptedModelWhileContended() async throws {
    let (router, _) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)

    _ = try await router.routeEmbeddingAndBegin(embeddingDesc("embed", 40))
    await router.setWaitClock(QueueClock().timing)
    _ = try await router.routeAndBegin(desc("chat", 50))  // preempts the busy embedding

    // Chat (50 GB) is resident on 80 GB, so reloading embed (40 GB) still needs
    // room the higher-priority chat holds; the cooldown refuses it.
    var refusedWithYielding = false
    do {
      _ = try await expiredRoute(router, model: embeddingDesc("embed", 40), kind: .embedding).get()
      fail("expected modelYielding during the reload cooldown")
    } catch let err as ModelRouter.RouteError {
      if case .modelYielding = err {
        refusedWithYielding = true
      } else {
        throw err
      }
    }
    expect(refusedWithYielding) == true
  }

  func testPinnedModelSurvivesHigherPriorityContention() async throws {
    let (router, created) = makePreemptRouter(totalGB: 80, preemptCooldownMillis: 60_000)

    _ = try await router.routeAndBegin(
      desc("pinned", 40), loadConfig: ModelLoadConfig(pinned: true))
    await router.requestDone(modelID: "pinned")  // idle, but pinned

    var refusedWithHeadroom = false
    do {
      _ = try await expiredRoute(router, model: desc("B", 50)).get()
      fail("expected insufficientHeadroom because the pinned model cannot be evicted")
    } catch let err as ModelRouter.RouteError {
      if case .insufficientHeadroom = err {
        refusedWithHeadroom = true
      } else {
        throw err
      }
    }
    expect(refusedWithHeadroom) == true
    expect(created.getAll()[0].didStop) == false
  }

  func testBrokerEventMapsRouterPreemptionToModelPreemptedKind() {
    let event = BrokerEvent(routerEvent: .modelPreempted(modelID: "embed", kind: .embedding))
    expect(event.kind) == .modelPreempted
    expect(event.model) == "embed"
    expect(event.message) == "preempted embedding model=embed"
  }

  func testConcurrentEmbeddingRoutesShareLoadingTask() async throws {
    let model = embeddingDesc("embed", 10)
    let embeddingServer = FakeModelServer(
      modelID: model.id, kind: .embedding, sizeBytes: model.sizeBytes)
    let delayedSpawner = DelayedModelServerSpawner(server: embeddingServer)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: delayedSpawner.makeSpawner()
    )

    async let firstServer = router.routeEmbeddingAndBegin(model)
    await delayedSpawner.waitUntilStarted()
    async let secondServer = router.routeEmbeddingAndBegin(model)
    await Task.yield()
    await delayedSpawner.release()

    let routedServers = try await [firstServer, secondServer]
    expect(routedServers[0] === routedServers[1]) == true
    let delayedSpawnCount = await delayedSpawner.spawnCount()
    expect(delayedSpawnCount) == 1

    let snapshot = await router.snapshot()
    expect(snapshot.loaded.count) == 1
    expect(snapshot.loaded.first?.inFlightRequests) == 2
  }

  func testEmbeddingLoadFailureClearsLoadingStateForRetry() async throws {
    let model = embeddingDesc("embed", 10)
    let embeddingServer = FakeModelServer(
      modelID: model.id, kind: .embedding, sizeBytes: model.sizeBytes)
    let retrySpawner = RetryModelServerSpawner(server: embeddingServer)
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: retrySpawner.makeSpawner()
    )

    do {
      _ = try await router.routeEmbeddingAndBegin(model)
      fail("expected first embedding load to fail")
    } catch let error as ModelRouter.RouteError {
      guard case .backendLaunchFailed = error else {
        fail("expected backendLaunchFailed, got \(error)")
        return
      }
    }

    let routedServer = try await router.routeEmbeddingAndBegin(model)
    expect(routedServer === embeddingServer) == true
    let retrySpawnCount = await retrySpawner.spawnCount()
    expect(retrySpawnCount) == 2
  }

  // MARK: - Admission queue

  private func makeQueueRouter(
    totalGB: Int64,
    requestWaitTimeoutMillis: UInt64
  ) -> ModelRouter {
    let memory = MemoryModel(totalGB: totalGB)
    let spawner = makeRecordingSpawner(memory: memory)
    return ModelRouter(
      reserveBytes: 0,
      memoryProbe: memory.probe(),
      spawner: spawner,
      settleAttempts: 5,
      settleIntervalMillis: 1,
      requestWaitTimeoutMillis: requestWaitTimeoutMillis
    )
  }

  private func waitForQueued(_ count: Int, router: ModelRouter) async throws {
    try await waitForQueueState("\(count) queued requests", router: router) {
      await router.weightStatus().queued == count
    }
  }

  private func expiredRoute(
    _ router: ModelRouter, model: ModelDescriptor, kind: SwiftLMTrace.BackendKind = .chat
  ) async throws -> Result<ModelServer, Error> {
    let clock = QueueClock()
    await router.setWaitClock(clock.timing)
    let request = Task { try await router.routeAndBegin(model, kind: kind) }
    defer { request.cancel() }
    try await waitForQueued(1, router: router)
    let fired = clock.advance(by: .seconds(1))
    expect(fired) == 1
    try await waitForQueued(0, router: router)
    return await request.result
  }

  func testContendedLoadParksUntilMemoryFrees() async throws {
    let router = makeQueueRouter(totalGB: 80, requestWaitTimeoutMillis: 5_000)
    // A busy chat model holds 50 GB and nothing lower-priority can be evicted.
    _ = try await router.routeAndBegin(desc("A", 50))
    let bModel = desc("B", 50)
    async let second: ModelServer = router.routeAndBegin(bModel)
    try await waitForQueued(1, router: router)
    var snap = await router.snapshot()
    expect(snap.loaded.map(\.modelID)) == ["A"]  // B is parked, not loaded

    await router.unload(modelID: "A")  // frees 50 GB and wakes the waiter
    _ = try await second
    snap = await router.snapshot()
    expect(snap.loaded.map(\.modelID)) == ["B"]
  }

  func testHigherPriorityWaiterAdmittedFirstWhenRoomFrees() async throws {
    let router = makeQueueRouter(totalGB: 80, requestWaitTimeoutMillis: 300)
    let clock = QueueClock()
    await router.setWaitClock(clock.timing)
    // A busy 40 GB chat model blocks both waiters until it is unloaded.
    _ = try await router.routeAndBegin(desc("hog", 40))
    let embedModel = embeddingDesc("embed", 50)
    let vipModel = desc("vip", 50)
    async let embedTask: ModelServer = router.routeEmbeddingAndBegin(embedModel)
    try await waitForQueued(1, router: router)
    let early = clock.advance(by: .milliseconds(200))
    expect(early) == 0
    async let vipTask: ModelServer = router.routeAndBegin(vipModel)
    try await waitForQueued(2, router: router)

    // Freed room fits only one 50 GB load; the high-priority chat wins it.
    await router.unload(modelID: "hog")
    try await waitForQueueState("chat loaded and embedding parked again", router: router) {
      guard await router.weightStatus().queued == 1 else { return false }
      return await router.snapshot().loaded.contains { $0.modelID == "vip" }
    }
    _ = try await vipTask
    let snap = await router.snapshot()
    expect(snap.loaded.contains { $0.modelID == "vip" }) == true
    expect(snap.loaded.contains { $0.modelID == "embed" }) == false

    // The retry must retain the original 300 ms budget.
    let expired = clock.advance(by: .milliseconds(100))
    expect(expired) == 1
    try await waitForQueued(0, router: router)
    var embedTimedOut = false
    do {
      _ = try await embedTask
      fail("expected the lower-priority embed to time out")
    } catch let err as ModelRouter.RouteError {
      if case .insufficientHeadroom = err {
        embedTimedOut = true
      } else {
        throw err
      }
    }
    expect(embedTimedOut) == true
  }

  func testMemoryRetrySkipsAnOversizedLoadWithoutRestartingItsDeadline() async throws {
    let router = makeQueueRouter(totalGB: 80, requestWaitTimeoutMillis: 300)
    let clock = QueueClock()
    await router.setWaitClock(clock.timing)
    _ = try await router.routeAndBegin(desc("busy", 40))
    let large = desc("large", 90)
    let small = desc("small", 50)
    let first = Task { try await router.routeAndBegin(large) }
    defer { first.cancel() }
    try await waitForQueued(1, router: router)
    clock.advance(by: .milliseconds(200))
    let second = Task { try await router.routeAndBegin(small) }
    defer { second.cancel() }
    try await waitForQueued(2, router: router)

    await router.unload(modelID: "busy")
    try await waitForQueueState("smaller load admitted", router: router) {
      await router.snapshot().loaded.contains { $0.modelID == "small" }
    }
    _ = try await second.value
    try await waitForQueued(1, router: router)
    let expired = clock.advance(by: .milliseconds(100))
    expect(expired) == 1
    try await waitForQueued(0, router: router)
    guard case .failure(let error as ModelRouter.RouteError) = await first.result,
      case .insufficientHeadroom = error
    else {
      fail("The first request did not expire at its original deadline.")
      return
    }
  }

  func testParkedLoadTimesOutWhenRoomNeverFrees() async throws {
    let router = makeQueueRouter(totalGB: 20, requestWaitTimeoutMillis: 100)
    var timedOut = false
    do {
      _ = try await expiredRoute(router, model: desc("huge", 50)).get()
      fail("expected insufficientHeadroom after the wait budget expired")
    } catch let err as ModelRouter.RouteError {
      if case .insufficientHeadroom = err {
        timedOut = true
      } else {
        throw err
      }
    }
    expect(timedOut) == true
  }

  func testAdmissionQueueFullKeepsHeadroomError() async throws {
    let router = makeQueueRouter(totalGB: 20, requestWaitTimeoutMillis: 5_000)
    let recorder = ParkedTaskOutcomeRecorder()
    var parkedTasks: [Task<Void, Never>] = []
    parkedTasks.reserveCapacity(256)
    for index in 0..<256 {
      let model = desc("huge-\(index)", 50)
      parkedTasks.append(
        Task {
          do {
            _ = try await router.routeAndBegin(model)
            await recorder.recordFailure("parked request \(index) unexpectedly completed")
          } catch let error as ModelRouter.RouteError {
            guard case .powerPaused = error else {
              await recorder.recordFailure(
                "expected parked request \(index) to fail with powerPaused, got \(error)"
              )
              return
            }
          } catch {
            await recorder.recordFailure("unexpected error \(error)")
          }
        })
    }
    try await waitForQueued(parkedTasks.count, router: router)

    do {
      _ = try await router.routeAndBegin(desc("overflow", 50))
      fail("expected the overflow request to surface insufficientHeadroom")
    } catch let error as ModelRouter.RouteError {
      guard case .insufficientHeadroom(let id, _, _) = error else { throw error }
      expect(id) == "overflow"
    }

    await router.applyPowerThrottle(.hard, haltReason: "low_power_mode")
    for task in parkedTasks {
      _ = await task.result
    }
    let failures = await recorder.messages()
    expect(failures.isEmpty) == true
  }

  // MARK: - Concurrency queue

  private func makeChatRouter(chatMaxConcurrency: Int) -> ModelRouter {
    ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: makeRecordingSpawner(),
      chatMaxConcurrency: chatMaxConcurrency
    )
  }

  private func makeEmbeddingRouter(embeddingMaxConcurrency: Int) -> ModelRouter {
    ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: makeRecordingSpawner(),
      embeddingMaxConcurrency: embeddingMaxConcurrency
    )
  }

  private func waitForQueueState(
    _ description: String, router: ModelRouter, until observed: () async -> Bool
  ) async throws {
    for _ in 0..<1_024 {
      if await observed() { return }
      await Task.yield()
    }
    throw await abandonQueueState(description, router: router)
  }

  /// Wait until `admission` suspends at `gate`, and fail if the admission finishes first.
  private func waitForGate<Success: Sendable>(
    _ description: String,
    _ gate: ReclaimGate,
    admission: Task<Success, any Error>,
    router: ModelRouter
  ) async throws {
    Task {
      _ = await admission.result
      gate.stopObserving()
    }
    await gate.arrival()
    if !gate.started {
      throw await abandonQueueState(description, router: router)
    }
  }

  private func abandonQueueState(_ description: String, router: ModelRouter) async -> any Error {
    // Drain existing waiters and reject late arrivals before awaiting child task cleanup.
    await router.applyPowerThrottle(.hard)
    await router.shutdownAll()
    return TestModelServerError.missingQueueState(description)
  }

  func testPreemptionReservesAdmissionForHigherPriorities() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 1)
    let config = ModelLoadConfig(contextLength: 256, chat: ChatLoadOptions(preemption: true))
    func admit(_ priority: RequestPriority) async throws {
      _ = try await RequestPriority.$current.withValue(priority) {
        try await router.routeAndBegin(model, loadConfig: config)
      }
    }
    try await admit(.background)
    try await admit(.background)
    let queued = Task { try await admit(.background) }
    try await waitForQueueState("third background request waiting at the broker", router: router) {
      await router.weightStatus().queued == 1
    }
    try await admit(.normal)
    try await admit(.foreground)
    let status = await router.weightStatus()
    expect(status.running) == 4
    expect(status.queued) == 1
    queued.cancel()
    let result = await queued.result
    guard case .failure(is CancellationError) = result else {
      fail("The broker did not cancel the queued request.")
      return
    }
    for _ in 0..<status.running { await router.requestDone(modelID: model.id) }
  }

  func testPromotionAtTheQueueDeadlineCannotAdmitAnExpiredBackgroundRequest() async throws {
    let clock = QueueClock()
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: makeRecordingSpawner(),
      chatMaxConcurrency: 1,
      requestWaitTimeoutMillis: 0,
      priorityClock: clock.timing.now
    )
    await router.setWaitClock(clock.timing)
    let model = desc("A", 1)
    let config = ModelLoadConfig(contextLength: 256, chat: ChatLoadOptions(preemption: true))
    @Sendable func admit(_ priority: RequestPriority) async throws {
      _ = try await RequestPriority.$current.withValue(priority) {
        try await router.routeAndBegin(model, loadConfig: config)
      }
    }
    // SwiftLM can suspend background and normal work, run one foreground request and queue another.
    try await admit(.background)
    try await admit(.normal)
    try await admit(.foreground)
    try await admit(.foreground)
    await router.setQueueTimeoutNanos(10_000_000_000)
    let expired = Task { try await admit(.background) }
    defer { expired.cancel() }
    try await waitForQueued(1, router: router)
    await router.setQueueTimeoutNanos(20_000_000_000)
    let live = Task { try await admit(.foreground) }
    defer { live.cancel() }
    try await waitForQueued(2, router: router)

    // The older waiter now has foreground priority. Release a slot before its alarm runs.
    let delayed = clock.elapse(by: .seconds(10))
    expect(delayed.count) == 1
    await router.requestDone(modelID: model.id)
    try await waitForQueued(0, router: router)
    guard case .failure(let error as ModelRouter.RouteError) = await expired.result else {
      fail("The router admitted the expired background request after promotion.")
      return
    }
    expect(error) == .concurrencyLimitExceeded(modelID: model.id, limit: 2)
    try await live.value
    for fire in delayed { fire() }
    let status = await router.weightStatus()
    expect(status.running) == 4
    for _ in 0..<status.running { await router.requestDone(modelID: model.id) }
  }

  func testBackgroundWaiterCanUseForegroundSlotAfterTenSeconds() async throws {
    let clock = OSAllocatedUnfairLock(initialState: ContinuousClock.now)
    let now: @Sendable () -> ContinuousClock.Instant = { clock.withLock { $0 } }
    let router = ModelRouter(
      reserveBytes: 0,
      memoryProbe: abundantMemoryProbe,
      spawner: makeRecordingSpawner(),
      chatMaxConcurrency: 1,
      priorityClock: now
    )
    let model = desc("A", 1)
    let config = ModelLoadConfig(contextLength: 256, chat: ChatLoadOptions(preemption: true))
    let order = OrderRecorder()
    try await RequestPriority.$current.withValue(.foreground) {
      for _ in 0..<4 {
        _ = try await router.routeAndBegin(model, loadConfig: config)
      }
    }
    async let background: Void = RequestPriority.$current.withValue(.background) {
      try await acquireThenRecord(router: router, model: model, index: 0, order: order)
    }
    try await waitForQueueState("background request waiting", router: router) {
      await router.weightStatus().queued == 1
    }
    clock.withLock { $0 = $0.advanced(by: .seconds(9)) }
    async let foreground: Void = RequestPriority.$current.withValue(.foreground) {
      try await acquireThenRecord(router: router, model: model, index: 1, order: order)
    }
    try await waitForQueueState("both requests waiting", router: router) {
      await router.weightStatus().queued == 2
    }
    await router.requestDone(modelID: model.id)
    try await waitForQueueState("foreground request admitted", router: router) {
      await order.values() == [1]
    }
    async let later: Void = RequestPriority.$current.withValue(.foreground) {
      try await acquireThenRecord(router: router, model: model, index: 2, order: order)
    }
    try await waitForQueueState("another foreground request waiting", router: router) {
      await router.weightStatus().queued == 2
    }
    clock.withLock { $0 = $0.advanced(by: .seconds(1)) }
    await router.requestDone(modelID: model.id)
    try await waitForQueueState("promoted request admitted", router: router) {
      await order.values() == [1, 0]
    }
    await router.requestDone(modelID: model.id)
    try await waitForQueueState("last foreground request admitted", router: router) {
      await order.values() == [1, 0, 2]
    }
    _ = try await (foreground, background, later)
    for _ in 0..<4 { await router.requestDone(modelID: model.id) }
  }

  func testForegroundChatAcquiresSlotBeforeEarlierBackgroundChat() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 1)
    let order = OrderRecorder()
    _ = try await router.routeAndBegin(model)
    async let background: Void = RequestPriority.$current.withValue(.background) {
      try await acquireThenRecord(router: router, model: model, index: 0, order: order)
    }
    try await waitForQueueState("background request parked", router: router) {
      await router.weightStatus().queued == 1
    }
    async let foreground: Void = RequestPriority.$current.withValue(.foreground) {
      try await acquireThenRecord(router: router, model: model, index: 1, order: order)
    }
    try await waitForQueueState("both requests parked", router: router) {
      await router.weightStatus().queued == 2
    }
    await router.requestDone(modelID: model.id)
    try await waitForQueueState("first admission", router: router) {
      await order.values().count == 1
    }
    let first = await order.values()
    expect(first) == [1]
    let pending = await router.weightStatus()
    expect(pending.queued) == 1
    expect(pending.running) == 1
    await router.requestDone(modelID: model.id)
    try await waitForQueueState("second admission", router: router) {
      await order.values().count == 2
    }
    _ = try await (foreground, background)
    let recorded = await order.values()
    expect(recorded) == [1, 0]
    await router.requestDone(modelID: model.id)
  }

  func testCancellationRemovesParkedChatBeforeActiveRequestFinishes() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 1)
    _ = try await router.routeAndBegin(model)
    let completion = OrderRecorder()
    let waiter = Task {
      do {
        _ = try await router.routeAndBegin(model)
        await completion.append(0)
      } catch {
        await completion.append(1)
        throw error
      }
    }
    defer { waiter.cancel() }
    try await waitForQueueState("second request parked", router: router) {
      await router.weightStatus().queued == 1
    }
    waiter.cancel()
    try await waitForQueueState("canceled request removed", router: router) {
      guard await router.weightStatus().queued == 0 else { return false }
      return await completion.values().count == 1
    }
    let result = await waiter.result
    let active = await router.weightStatus()
    expect(active.running) == 1
    expect(active.queued) == 0
    await router.requestDone(modelID: model.id)
    guard case .failure(let failure) = result else {
      fail("The router admitted the canceled request.")
      return
    }
    expect(failure is CancellationError) == true
    let idle = await router.weightStatus()
    expect(idle.running) == 0
  }

  func testChatContentionQueuesThenProceeds() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 10)
    _ = try await router.routeAndBegin(model)  // holds the only slot

    async let second = router.routeAndBegin(model)
    try await waitForQueued(1, router: router)
    var snapshot = await router.snapshot()
    expect(snapshot.loaded.first?.inFlightRequests) == 1

    await router.requestDone(modelID: model.id)
    _ = try await second
    snapshot = await router.snapshot()
    expect(snapshot.loaded.first?.inFlightRequests) == 1
  }

  func testEmbeddingContentionAdmitsPastRouterLimit() async throws {
    let router = makeEmbeddingRouter(embeddingMaxConcurrency: 1)
    let model = embeddingDesc("embed", 10)
    let first = try await router.routeEmbeddingAndBegin(model)
    let second = try await router.routeEmbeddingAndBegin(model)

    expect(first === second) == true
    let snapshot = await router.snapshot()
    expect(snapshot.loaded.first?.inFlightRequests) == 2
  }

  func testExpiredWaiterHandsTheSlotToTheNextRequestBeforeItsAlarmRuns() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let clock = QueueClock()
    await router.setWaitClock(clock.timing)
    await router.setQueueTimeoutNanos(50_000_000)
    let model = desc("A", 1)
    _ = try await router.routeAndBegin(model)
    let expired = Task { try await router.routeAndBegin(model) }
    defer { expired.cancel() }
    try await waitForQueued(1, router: router)
    let delayed = clock.elapse(by: .milliseconds(50))
    expect(delayed.count) == 1
    let next = Task { try await router.routeAndBegin(model) }
    defer { next.cancel() }
    try await waitForQueued(2, router: router)
    await router.requestDone(modelID: model.id)
    try await waitForQueued(0, router: router)
    guard case .failure(let error as ModelRouter.RouteError) = await expired.result else {
      fail("The expired request used the free slot.")
      return
    }
    expect(error) == .concurrencyLimitExceeded(modelID: model.id, limit: 1)
    _ = try await next.value
    let last = Task { try await router.routeAndBegin(model) }
    defer { last.cancel() }
    try await waitForQueued(1, router: router)
    for fire in delayed { fire() }
    await router.requestDone(modelID: model.id)
    _ = try await last.value
    await router.requestDone(modelID: model.id)
  }

  func testMemoryReleaseCannotAdmitAnExpiredRequestBeforeItsAlarmRuns() async throws {
    let router = makeQueueRouter(totalGB: 80, requestWaitTimeoutMillis: 200)
    let clock = QueueClock()
    await router.setWaitClock(clock.timing)
    _ = try await router.routeAndBegin(desc("busy", 50))
    let model = desc("queued", 50)
    let request = Task { try await router.routeAndBegin(model) }
    defer { request.cancel() }
    try await waitForQueued(1, router: router)
    let delayed = clock.elapse(by: .milliseconds(200))
    expect(delayed.count) == 1
    await router.unload(modelID: "busy")
    guard case .failure(let error as ModelRouter.RouteError) = await request.result,
      case .insufficientHeadroom = error
    else {
      fail("The router admitted the request after its memory wait expired.")
      return
    }
    for fire in delayed { fire() }
    let status = await router.weightStatus()
    expect(status.running) == 0
    expect(status.queued) == 0
  }

  func testZeroQueueBudgetAllowsImmediateAdmissionWithoutParking() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    var clock = QueueClock().timing
    clock.schedule = { _, fire in
      XCTFail("A zero queue budget must not schedule a timer.")
      fire()
      return { () }
    }
    await router.setWaitClock(clock)
    await router.setQueueTimeoutNanos(0)
    let model = desc("A", 1)
    _ = try await router.routeAndBegin(model)
    do {
      _ = try await router.routeAndBegin(model)
      fail("The router admitted the second request without a free slot.")
    } catch let error as ModelRouter.RouteError {
      guard case .concurrencyLimitExceeded = error else { throw error }
      expect(error) == .concurrencyLimitExceeded(modelID: model.id, limit: 1)
    }
    await router.requestDone(modelID: model.id)
    _ = try await router.routeAndBegin(model)
    await router.requestDone(modelID: model.id)
  }

  func testChatQueueTimeoutSurfacesConcurrencyLimit() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    await router.setQueueTimeoutNanos(50_000_000)
    let model = desc("A", 10)
    _ = try await router.routeAndBegin(model)  // never released

    let result = try await expiredRoute(router, model: model)
    switch result {
    case .failure(let error as ModelRouter.RouteError):
      guard case .concurrencyLimitExceeded = error else {
        fail("expected concurrencyLimitExceeded, got \(error)")
        return
      }
    case .failure(let error):
      fail("expected concurrencyLimitExceeded, got unexpected error \(error)")
    case .success:
      fail("expected concurrencyLimitExceeded after the queue wait timed out")
    }
  }

  func testEmbeddingQueueTimeoutDoesNotRejectAtRouterLimit() async throws {
    let router = makeEmbeddingRouter(embeddingMaxConcurrency: 1)
    await router.setQueueTimeoutNanos(50_000_000)
    let model = embeddingDesc("embed", 10)
    _ = try await router.routeEmbeddingAndBegin(model)
    _ = try await router.routeEmbeddingAndBegin(model)

    let snapshot = await router.snapshot()
    expect(snapshot.loaded.first?.inFlightRequests) == 2
  }

  func testChatDefaultWidthAdmitsUpToLimitThenQueues() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 4)
    await router.setQueueTimeoutNanos(50_000_000)
    let model = desc("A", 10)
    for _ in 0..<4 {
      _ = try await router.routeAndBegin(model)  // four admitted without waiting
    }
    let snapshot = await router.snapshot()
    expect(snapshot.loaded.first?.inFlightRequests) == 4

    let result = try await expiredRoute(router, model: model)
    switch result {
    case .failure(let error as ModelRouter.RouteError):
      guard case .concurrencyLimitExceeded = error else {
        fail("expected concurrencyLimitExceeded, got \(error)")
        return
      }
    case .failure(let error):
      fail("expected concurrencyLimitExceeded, got unexpected error \(error)")
    case .success:
      fail("expected the fifth request to queue and time out")
    }
  }

  func testUnloadDrainsQueuedWaiter() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 10)
    _ = try await router.routeAndBegin(model)
    let second = Task { try await router.routeAndBegin(model) }
    try await waitForQueued(1, router: router)
    await router.unload(modelID: model.id)

    let result = await second.result
    switch result {
    case .failure(let error as ModelRouter.RouteError):
      guard case .queueDrained(let drainedModelID) = error else {
        fail("expected queueDrained, got \(error)")
        return
      }
      expect(drainedModelID) == model.id
    case .failure(let error):
      fail("expected queueDrained, got unexpected error \(error)")
    case .success:
      fail("expected the drained waiter to surface an error rather than hang")
    }
  }

  func testHardCancelsQueuedConcurrencyWaiterAsPowerPaused() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 10)
    _ = try await router.routeAndBegin(model)
    let second = Task { try await router.routeAndBegin(model) }
    try await waitForQueued(1, router: router)
    await router.applyPowerThrottle(.hard, haltReason: "low_power_mode")

    let result = await second.result
    switch result {
    case .failure(let error as ModelRouter.RouteError):
      guard case .powerPaused(let reason) = error else {
        fail("expected powerPaused, got \(error)")
        return
      }
      expect(reason) == "low_power_mode"
    case .failure(let error):
      fail("expected powerPaused, got unexpected error \(error)")
    case .success:
      fail("expected queued waiter to fail with powerPaused")
    }
  }

  func testHardCancelsQueuedAdmissionWaiterAsPowerPaused() async throws {
    let router = makeQueueRouter(totalGB: 80, requestWaitTimeoutMillis: 5_000)
    _ = try await router.routeAndBegin(desc("A", 50))
    let waitingModel = desc("B", 50)
    let second = Task { try await router.routeAndBegin(waitingModel) }
    try await waitForQueued(1, router: router)
    await router.applyPowerThrottle(.hard, haltReason: "low_power_mode")

    let result = await second.result
    switch result {
    case .failure(let error as ModelRouter.RouteError):
      guard case .powerPaused(let reason) = error else {
        fail("expected powerPaused, got \(error)")
        return
      }
      expect(reason) == "low_power_mode"
    case .failure(let error):
      fail("expected powerPaused, got unexpected error \(error)")
    case .success:
      fail("expected queued admission waiter to fail with powerPaused")
    }
  }

  func testChatWaitersWakeInFifoOrder() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 1)
    let model = desc("A", 10)
    _ = try await router.routeAndBegin(model)  // holds the only slot

    let order = OrderRecorder()
    let w0 = Task {
      try await acquireThenRecord(router: router, model: model, index: 0, order: order)
    }
    try await waitForQueued(1, router: router)
    let w1 = Task {
      try await acquireThenRecord(router: router, model: model, index: 1, order: order)
    }
    try await waitForQueued(2, router: router)
    let w2 = Task {
      try await acquireThenRecord(router: router, model: model, index: 2, order: order)
    }
    try await waitForQueued(3, router: router)

    for count in 1...3 {
      await router.requestDone(modelID: model.id)
      try await waitForQueueState("chat waiter admitted", router: router) {
        await order.values().count == count
      }
    }
    let w0Result = await w0.result
    let w1Result = await w1.result
    let w2Result = await w2.result
    for result in [w0Result, w1Result, w2Result] {
      guard case .success = result else {
        if case .failure(let error) = result {
          fail("expected queued waiter to acquire a slot, got \(error)")
        } else {
          fail("expected queued waiter to acquire a slot")
        }
        return
      }
    }
    let recorded = await order.values()
    expect(recorded) == [0, 1, 2]
  }
}

// MARK: - ModelRouterTests

extension ModelRouterTests {
  private var clusterConfig: ModelLoadConfig {
    ModelLoadConfig(chat: ChatLoadOptions(cluster: ClusterLoadOptions(plan: Data([1]))))
  }

  private func expectBackendConflict(
    _ router: ModelRouter,
    model: ModelDescriptor,
    kind: SwiftLMTrace.BackendKind = .chat,
    config: ModelLoadConfig? = nil,
    cluster: Bool = false
  ) async throws {
    do {
      _ = try await router.routeAndBegin(
        model, kind: kind, loadConfig: config, requestID: UUID(), cluster: cluster)
      await router.requestDone(modelID: model.id, kind: kind)
      fail("The router admitted a request to the wrong backend.")
    } catch let error as ModelRouter.RouteError {
      guard error == .loadConfigConflict(modelID: model.id) else { throw error }
    }
  }

  func testOnlyExplicitPreloadCanSwitchBetweenLocalAndClusterChat() async throws {
    let (router, servers) = makeRouter()
    let model = desc("A", 1)
    try await expectBackendConflict(router, model: model, cluster: true)
    try await expectBackendConflict(router, model: model, config: clusterConfig, cluster: true)
    expect(servers()).to(beEmpty())
    let local = try await router.routeAndBegin(model)
    await router.requestDone(modelID: model.id)
    try await expectBackendConflict(router, model: model, cluster: true)
    expect(local.isRunning) == true
    let cluster = try await router.routeAndBegin(model, loadConfig: clusterConfig)
    await router.requestDone(modelID: model.id)
    expect(local.isRunning) == false
    try await expectBackendConflict(router, model: model)
    try await expectBackendConflict(router, model: model, kind: .video)
    try await expectBackendConflict(router, model: model, config: .default, cluster: true)
    let same = try await router.routeAndBegin(model, cluster: true)
    expect(same === cluster) == true
    await router.requestDone(modelID: model.id)
    let replacement = try await router.routeAndBegin(model, loadConfig: .default)
    expect(cluster.isRunning) == false
    expect(replacement.isRunning) == true
    expect(servers().count) == 3
    await router.requestDone(modelID: model.id)
  }

  func testInterruptedClusterReopensBeforeAcceptingTheNextCall() async throws {
    let (router, servers) = makeRouter()
    let model = desc("A", 1)
    let first = try await router.routeAndBegin(model, loadConfig: clusterConfig)
    await router.requestDone(modelID: model.id)
    let id = UUID()
    let active = try await router.routeAndBegin(model, requestID: id, cluster: true)
    expect(active === first) == true
    await router.clusterDone(modelID: model.id, server: active, requestID: id, interrupted: true)
    expect(first.isRunning) == false
    try await expectBackendConflict(router, model: model)
    let next = try await router.routeAndBegin(model, cluster: true)
    expect(next === first) == false
    expect(servers().count) == 2
    await router.clusterDone(modelID: model.id, server: active, requestID: id, interrupted: true)
    expect(next.isRunning) == true
    let work = await router.snapshot().loaded.first?.inFlightRequests
    expect(work) == 1
    await router.requestDone(modelID: model.id)
  }

  func testLocalChatCannotJoinPendingClusterPreload() async throws {
    let model = desc("A", 1)
    let gate = DelayedModelServerSpawner(
      server: FakeModelServer(modelID: model.id, kind: .chat, sizeBytes: gb))
    let router = ModelRouter(
      reserveBytes: 0, memoryProbe: abundantMemoryProbe, spawner: gate.makeSpawner())
    let config = clusterConfig
    async let preload = router.routeAndBegin(model, loadConfig: config)
    await gate.waitUntilStarted()
    let result = OrderRecorder()
    let local = Task {
      do {
        _ = try await router.routeAndBegin(model, requestID: UUID())
        await result.append(0)
      } catch let error as ModelRouter.RouteError {
        await result.append(1)
        throw error
      }
    }
    do {
      try await waitForQueueState("local chat rejection before cluster startup", router: router) {
        await result.values().count == 1
      }
    } catch {
      await gate.release()
      throw error
    }
    await gate.release()
    _ = try await preload
    await router.requestDone(modelID: model.id)
    guard case .failure(let error as ModelRouter.RouteError) = await local.result else {
      fail("The router did not reject local chat during cluster startup.")
      return
    }
    expect(error) == .loadConfigConflict(modelID: model.id)
  }

  func testClusterRestoreFailurePreservesBackendUntilRetry() async throws {
    let model = desc("A", 1)
    let original = FakeModelServer(modelID: model.id, kind: .chat, sizeBytes: gb)
    let restored = FakeModelServer(modelID: model.id, kind: .chat, sizeBytes: gb)
    let retry = RetryModelServerSpawner(server: restored)
    let spawn = retry.makeSpawner()
    let config = clusterConfig
    let spawner: ModelServerSpawner = { target, kind, requested in
      guard requested == config else { throw TestModelServerError.failed }
      if original.didSpawn { return try await spawn(target, kind, requested) }
      original.spawn()
      return original
    }
    let router = ModelRouter(reserveBytes: 0, memoryProbe: abundantMemoryProbe, spawner: spawner)
    _ = try await router.routeAndBegin(model, loadConfig: config)
    await router.requestDone(modelID: model.id)
    _ = await router.releaseIdleWeights()
    try await expectBackendConflict(router, model: model)
    do {
      _ = try await router.routeAndBegin(model, cluster: true)
      fail("The first cluster restore should fail.")
    } catch let error as ModelRouter.RouteError {
      guard error == .backendLaunchFailed(modelID: model.id) else { throw error }
    }
    try await expectBackendConflict(router, model: model)
    let before = await router.weightStatus()
    expect(before.releasedIDs) == [model.id]
    expect(before.restoreFailures) == 1
    let result = try await router.routeAndBegin(model, cluster: true)
    expect(result === restored) == true
    let after = await router.weightStatus()
    expect(after.restores) == 1
    await router.requestDone(modelID: model.id)
  }

  func testClusterAdmissionRechecksReleasedConfigurationAfterWaitingForMemory() async throws {
    let router = makeQueueRouter(totalGB: 20, requestWaitTimeoutMillis: 5_000)
    let model = desc("cluster", 12)
    _ = try await router.routeAndBegin(model, loadConfig: clusterConfig)
    await router.requestDone(modelID: model.id)
    _ = await router.releaseIdleWeights()
    _ = try await router.routeAndBegin(desc("busy", 12))
    let waiting = Task { try await router.routeAndBegin(model, cluster: true) }
    defer { waiting.cancel() }
    try await waitForQueueState("cluster waiting for memory", router: router) {
      await router.weightStatus().queued == 1
    }
    await router.unload(modelID: model.id)
    await router.unload(modelID: "busy")
    do {
      _ = try await waiting.value
      fail("An unloaded cluster request must not start a local chat server.")
    } catch let error as ModelRouter.RouteError {
      guard error == .loadConfigConflict(modelID: model.id) else { throw error }
    }
    let loaded = await router.loadedModelInfos()
    expect(loaded).to(beEmpty())
  }

  func testClusterSerializesBatchesWithoutRestrictingOtherChatModels() async throws {
    let router = makeChatRouter(chatMaxConcurrency: 4)
    let model = desc("A", 1)
    let server = try await router.routeAndBegin(model, loadConfig: clusterConfig)
    await router.requestDone(modelID: model.id)
    _ = try await router.routeAndBegin(model, cluster: true)
    let second = Task { try await router.routeAndBegin(model, cluster: true) }
    defer { second.cancel() }
    try await waitForQueueState("second cluster batch waiting", router: router) {
      await router.weightStatus().queued == 1
    }
    let local = desc("B", 1)
    _ = try await router.routeAndBegin(local)
    _ = try await router.routeAndBegin(local)
    let status = await router.weightStatus()
    expect(status.running) == 3
    expect(status.queued) == 1
    await router.requestDone(modelID: model.id)
    let resumed = try await second.value
    expect(resumed === server) == true
    await router.requestDone(modelID: model.id)
    await router.requestDone(modelID: local.id)
    await router.requestDone(modelID: local.id)
  }
}

// MARK: - OrderRecorder

private actor OrderRecorder {
  private var recorded: [Int] = []
  func append(_ value: Int) { recorded.append(value) }
  func values() -> [Int] { recorded }
}

// MARK: - ParkedTaskOutcomeRecorder

private actor ParkedTaskOutcomeRecorder {
  private var failures: [String] = []

  func recordFailure(_ message: String) { failures.append(message) }
  func messages() -> [String] { failures }
}

/// Acquire a chat slot then record `index`. A free function so `async let` does
/// not send the non-Sendable test case across a concurrency boundary.
private func acquireThenRecord(
  router: ModelRouter,
  model: ModelDescriptor,
  index: Int,
  order: OrderRecorder
) async throws {
  _ = try await router.routeAndBegin(model)
  await order.append(index)
}

private actor DelayedModelServerSpawner {
  private let server: FakeModelServer
  private var startedContinuation: CheckedContinuation<Void, Never>?
  private var releaseContinuation: CheckedContinuation<Void, Never>?
  private var hasStarted = false
  private var count = 0

  init(server: FakeModelServer) {
    self.server = server
  }

  nonisolated func makeSpawner() -> ModelServerSpawner {
    { model, kind, _ in
      try await self.spawn(model: model, kind: kind)
    }
  }

  func waitUntilStarted() async {
    if hasStarted {
      return
    }
    await withCheckedContinuation { continuation in
      startedContinuation = continuation
    }
  }

  func release() {
    releaseContinuation?.resume()
    releaseContinuation = nil
  }

  func spawnCount() -> Int {
    count
  }

  private func spawn(
    model _: ModelDescriptor,
    kind _: SwiftLMTrace.BackendKind
  ) async throws -> ModelServer {
    count += 1
    hasStarted = true
    startedContinuation?.resume()
    startedContinuation = nil
    await withCheckedContinuation { continuation in
      releaseContinuation = continuation
    }
    try await server.spawn()
    try await server.waitReady()
    return server
  }
}

private actor RetryModelServerSpawner {
  private let server: FakeModelServer
  private var count = 0

  init(server: FakeModelServer) {
    self.server = server
  }

  nonisolated func makeSpawner() -> ModelServerSpawner {
    { model, kind, _ in
      try await self.spawn(model: model, kind: kind)
    }
  }

  func spawnCount() -> Int {
    count
  }

  private func spawn(
    model _: ModelDescriptor,
    kind _: SwiftLMTrace.BackendKind
  ) async throws -> ModelServer {
    count += 1
    if count == 1 {
      throw TestModelServerError.failed
    }
    try await server.spawn()
    try await server.waitReady()
    return server
  }
}

private func makeRecordingSpawner(
  created: FakesBox? = nil,
  memory: MemoryModel? = nil
) -> ModelServerSpawner {
  { model, kind, _ in
    let server = FakeModelServer(modelID: model.id, kind: kind, sizeBytes: model.sizeBytes)
    created?.append(server)
    memory?.register(server)
    try await server.spawn()
    try await server.waitReady()
    return server
  }
}

/// Small thread-safe list wrapper used to observe spawner output from outside.
private final class FakesBox: @unchecked Sendable {
  private var items: [FakeModelServer] = []
  private let lock = NSLock()
  func append(_ item: FakeModelServer) {
    lock.lock()
    items.append(item)
    lock.unlock()
  }
  func getAll() -> [FakeModelServer] {
    lock.lock()
    defer { lock.unlock() }
    return items
  }
}

private final class RouterEventsBox: @unchecked Sendable {
  private var items: [RouterLifecycleEvent] = []
  private let lock = NSLock()
  func append(_ item: RouterLifecycleEvent) {
    lock.lock()
    items.append(item)
    lock.unlock()
  }
  func getAll() -> [RouterLifecycleEvent] {
    lock.lock()
    defer { lock.unlock() }
    return items
  }
}
