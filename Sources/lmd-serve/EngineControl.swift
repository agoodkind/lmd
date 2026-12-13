//
//  EngineControl.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport
import SwiftLMControl
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMMonitor
import SwiftLMRuntime
import Synchronization

private let log = AppLogger.logger(category: "EngineControl")

final class EngineControl: Sendable {
  struct Memory: Encodable {
    let currentBytes: Int64?
    let peakBytes: Int64
    let cacheBytes: Int64?
    let reportingHosts: Int
  }

  let identity = UUID()
  private let stopping = Mutex(false)
  private let peak = Mutex<Int64>(0)

  var shuttingDown: Bool { stopping.withLock { $0 } }

  func observeShutdown() -> [DispatchSourceSignal] {
    [SIGTERM, SIGINT].map { signal in
      let source = DispatchSource.makeSignalSource(signal: signal, queue: .global())
      source.setEventHandler {
        self.stopping.withLock { $0 = true }
        log.notice("broker.draining")
      }
      source.resume()
      return source
    }
  }

  func memory(_ snapshot: ModelRouter.Snapshot) -> Memory {
    let reports = snapshot.loaded.compactMap(\.memory)
    let current = reports.reduce(Int128(0)) { $0 + Int128(max(0, $1.gpuActiveBytes)) }
    let cached = reports.reduce(Int128(0)) { $0 + Int128(max(0, $1.gpuCacheBytes)) }
    let complete = reports.count == snapshot.loaded.count
    // Concurrent host peaks can occur at different times. Never add them together.
    let maximum = reports.compactMap { $0.allocator?.peakBytes }.max() ?? 0
    let observed = peak.withLock { value in
      value = max(value, Int64(clamping: current), maximum)
      return value
    }
    return Memory(
      currentBytes: complete ? Int64(clamping: current) : nil,
      peakBytes: observed,
      cacheBytes: complete ? Int64(clamping: cached) : nil,
      reportingHosts: reports.count)
  }

  func publishMetrics(activity: RequestActivity.Snapshot, models: ModelRouter.Snapshot) {
    let reading = memory(models)
    SwiftLMMetrics.setGauge("lmd_request_active", Double(activity.activeRequests.count))
    SwiftLMMetrics.setGauge("lmd_metal_peak_bytes", Double(reading.peakBytes))
    if let bytes = reading.currentBytes {
      SwiftLMMetrics.setGauge("lmd_metal_current_bytes", Double(bytes))
    }
    let counts = activity.requests
    for (kind, count) in [
      ("submitted", counts.submitted), ("completed", counts.completed),
      ("failed", counts.failed), ("timed_out", counts.timedOut), ("cancelled", counts.cancelled),
    ] {
      SwiftLMMetrics.setGauge("lmd_request_count", Double(count), labels: [("state", kind)])
    }
  }
}

// MARK: - EngineWeights

struct EngineWeights: Encodable {
  let idleReleaseSeconds: Int
  let released: Bool
  let restoring: Bool
  let restores: Int
  let restoreFailures: Int
  let releasedModels: [String]

  init(_ value: ModelRouter.WeightStatus, config: BrokerConfig) {
    let secondsPerMinute = 60
    idleReleaseSeconds = config.idleMinutes * secondsPerMinute
    released = value.released
    restoring = value.restoring
    restores = value.restores
    restoreFailures = value.restoreFailures
    releasedModels = value.releasedIDs
  }
}

// MARK: - EngineStatus

struct EngineStatus: Encodable {
  struct Admission: Encodable {
    let running: Int
    let loading: Int
    let queued: Int
    let paused: Bool
    let releasing: Bool
    let shuttingDown: Bool
  }

  let instanceID: UUID
  let version = SwiftLMCore.version
  let ready: Bool
  let requests: RequestActivity.Counts
  let activeRequests: [RequestActivity.Active]
  let admission: Admission
  let weights: EngineWeights
  let memoryActual: EngineControl.Memory
  let responseStore: OpenAIResponses.StoreStatus
  let cache: UsageStore.CacheCounts
  let models: [LoadedSnapshot.LoadedModel]
  let maximumContextTokens: Int?
  let reasoningEffort: String?
  let reasoningEffortAliases: [String: String]?
  let reasoningSwitch: BackendReasoning.Thinking?
  let thermalState: String
  let memoryPressure: String
  let availableBytes: Int64
  let reserveBytes: Int64

  static func capture(_ state: BrokerState, pressure: MemoryPressureMonitor.Level) async -> Self {
    let (routes, status) = await state.router.engineSnapshot()
    let reading = await state.router.memoryReading()
    let reserve = await state.router.reserveBytes
    let resident = brokerLoadedSnapshot(
      state: state, snap: routes, reading: reading, reserveBytes: reserve
    ).models.sorted { $0.modelID < $1.modelID }
    let activity = state.activity.snapshot()
    let shutdown = state.engine.shuttingDown
    let reasoning = resident.count == 1 ? resident.first?.memory?.reasoning : nil
    return Self(
      instanceID: state.engine.identity,
      ready: !status.paused && !activity.releasing && !shutdown && pressure != .critical,
      requests: activity.requests,
      activeRequests: activity.activeRequests,
      admission: Admission(
        running: status.running,
        loading: status.loading,
        queued: status.queued,
        paused: status.paused,
        releasing: activity.releasing,
        shuttingDown: shutdown),
      weights: EngineWeights(status, config: state.config),
      memoryActual: state.engine.memory(routes),
      responseStore: await state.responses.storeStatus(),
      cache: await state.usage.cacheCounts,
      models: resident,
      maximumContextTokens: resident.count == 1 ? resident.first?.contextLength : nil,
      reasoningEffort: reasoning?.forcedEffort,
      reasoningEffortAliases: reasoning?.aliases,
      reasoningSwitch: reasoning.map { .init(rawValue: $0.thinks != nil) },
      thermalState: thermalName,
      memoryPressure: String(describing: pressure),
      availableBytes: reading.availableBytes,
      reserveBytes: reserve)
  }

  private static var thermalName: String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "unknown"
    }
  }
}

// MARK: - ModelRouter

extension ModelRouter {
  func engineSnapshot() -> (Snapshot, WeightStatus) {
    (snapshot(), weightStatus())
  }
}
