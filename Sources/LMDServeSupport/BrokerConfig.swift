//
//  BrokerConfig.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-05.
//  Copyright © 2026, all rights reserved.
//
//  Resolve TOML settings against built-in defaults before validating them.
//

@_exported import BrokerConfigKeys
import Foundation

// MARK: - Source

/// Supplies raw settings and distinguishes missing values from blank values.
public protocol BrokerConfigSource: Sendable {
  func raw(_ key: BrokerConfigKey) -> String?
}

/// Reads configuration from a process environment dictionary.
public struct EnvironmentConfigSource: BrokerConfigSource {
  private let environment: [String: String]

  public init(environment: [String: String] = ProcessInfo.processInfo.environment) {
    self.environment = environment
  }

  public func raw(_ key: BrokerConfigKey) -> String? {
    environment[key.rawValue]
  }
}

// MARK: - Error

/// Reports all invalid broker settings together.
public struct BrokerConfigError: Error, CustomStringConvertible {
  public struct Problem: Sendable {
    public let key: BrokerConfigKey
    public let raw: String?
    public let reason: String
  }

  public let problems: [Problem]

  public var description: String {
    let lines = problems.map { problem -> String in
      let shown = problem.raw.map { "\"\($0)\"" } ?? "<undefined>"
      return "  \(problem.key.tomlKey) (\(shown)): \(problem.reason)"
    }
    return "broker configuration is invalid:\n" + lines.joined(separator: "\n")
  }
}

// MARK: - Config

/// The validated broker settings for startup or reload.
public struct BrokerConfig: Equatable, Sendable {
  public let host: String
  public let bindHost: String
  public let port: Int
  public let reserveBytes: Int64
  public let embeddingMaxConcurrency: Int
  /// A blank budget lets the broker choose a limit from the cache size.
  public let embedBatchTokenBudget: Int?
  public let embedBatchMaxRows: Int
  public let embedPriorityMaxInputs: Int
  public let embedPriorityMaxTokens: Int
  public let embedSliceMaxTokens: Int
  public let embedPriorityLaneEnabled: Bool
  /// A blank limit lets the broker size the cache from available memory.
  public let mlxCacheLimitGB: Double?
  public let batteryThrottlePct: Int
  public let batteryMildPct: Int
  public let batteryResumePct: Int
  /// When true, AC power in High Power energy mode lifts the battery hard stop.
  public let batteryHighPowerOverride: Bool
  public let disableXPC: Bool
  public private(set) var idleMinutes: Int
  public private(set) var embeddingIdleMinutes: Int
  public let admissionMaxWaiters: Int
  public let admissionWaitMillis: Int
  public let evictionSettleAttempts: Int
  public let evictionSettleMillis: Int
  public let preemptionCooldownMillis: Int
  public let idleSweepSeconds: Int
  public let hostShutdownSeconds: Int
  public let prometheusMetrics: Bool
  public let powerSampleSeconds: Int

  public func canApplyLive(_ next: BrokerConfig) -> Bool {
    var candidate = next
    candidate.idleMinutes = idleMinutes
    candidate.embeddingIdleMinutes = embeddingIdleMinutes
    return candidate == self
  }

  private static let gigabyte: Int64 = 1_073_741_824

  public init(source: BrokerConfigSource) throws {
    var problems: [BrokerConfigError.Problem] = []

    func record(_ key: BrokerConfigKey, _ raw: String?, _ reason: String) {
      problems.append(.init(key: key, raw: raw, reason: reason))
    }

    // A required, non-empty string.
    func requireString(_ key: BrokerConfigKey) -> String? {
      guard let value = source.raw(key) else {
        record(key, nil, "must be defined")
        return nil
      }
      if value.isEmpty {
        record(key, value, "must not be empty")
        return nil
      }
      return value
    }

    func requireInt(_ key: BrokerConfigKey, min: Int? = nil, max: Int? = nil) -> Int? {
      guard let text = requireString(key) else {
        return nil
      }
      guard let value = Int(text) else {
        record(key, text, "must be an integer")
        return nil
      }
      if let min, value < min {
        record(key, text, "must be >= \(min)")
        return nil
      }
      if let max, value > max {
        record(key, text, "must be <= \(max)")
        return nil
      }
      return value
    }

    func requireDouble(_ key: BrokerConfigKey, min: Double? = nil) -> Double? {
      guard let text = requireString(key) else {
        return nil
      }
      guard let value = Double(text), value.isFinite else {
        record(key, text, "must be a number")
        return nil
      }
      if let min, value < min {
        record(key, text, "must be >= \(min)")
        return nil
      }
      return value
    }

    func requireBool(_ key: BrokerConfigKey) -> Bool? {
      guard let text = requireString(key) else {
        return nil
      }
      switch text.lowercased() {
      case "1", "true", "yes", "on":
        return true
      case "0", "false", "no", "off":
        return false
      default:
        record(key, text, "must be a boolean (1/0, true/false, yes/no, on/off)")
        return nil
      }
    }

    let hostValue = requireString(.host)
    let portValue = requireInt(.port, min: 1, max: 65_535)
    var resolvedHost = ""
    var resolvedBindHost = "::1"
    if let hostValue {
      switch hostValue {
      case "localhost", "[::1]":
        resolvedHost = hostValue
        resolvedBindHost = "::1"
      default:
        record(.host, hostValue, "must be localhost or [::1]")
      }
    }

    let reserveGB = requireInt(.reserveGB, min: 0, max: Int(Int64.max / Self.gigabyte))
    let embeddingConcurrency = requireInt(.embeddingMaxConcurrency, min: 1)
    let embedMaxRowsValue = requireInt(.embedBatchMaxRows, min: 1)
    let embedPriorityInputsValue = requireInt(.embedPriorityMaxInputs, min: 0)
    let embedPriorityTokensValue = requireInt(.embedPriorityMaxTokens, min: 0)
    let embedSliceTokensValue = requireInt(.embedSliceMaxTokens, min: 1)
    let embedPriorityLaneValue = requireBool(.embedPriorityLane)
    let throttlePct = requireInt(.batteryThrottlePct, min: 0, max: 100)
    let mildPct = requireInt(.batteryMildPct, min: 0, max: 100)
    let resumePct = requireInt(.batteryResumePct, min: 0, max: 100)
    // The mild band must sit above the hard stop and below the resume point, so
    // the levels stay ordered: hard <= mild <= resume with both gaps non-empty.
    if let throttlePct, let mildPct, mildPct <= throttlePct {
      record(
        .batteryMildPct, String(mildPct),
        "must be greater than \(BrokerConfigKey.batteryThrottlePct.tomlKey) (\(throttlePct))")
    }
    if let mildPct, let resumePct, mildPct >= resumePct {
      record(
        .batteryMildPct, String(mildPct),
        "must be less than \(BrokerConfigKey.batteryResumePct.tomlKey) (\(resumePct))")
    }
    let batteryHighPowerOverrideValue = requireBool(.batteryHighPowerOverride)
    let disableXPC = requireBool(.disableXPC)
    let idleMinutes = requireInt(.idleMinutes, min: 0)
    let embeddingIdleMinutes = requireInt(.embeddingIdleMinutes, min: 0)
    let admissionMaxWaitersValue = requireInt(.admissionMaxWaiters, min: 1, max: Int(Int32.max))
    let admissionWaitMillisValue = requireInt(.admissionWaitMillis, min: 1, max: Int(Int32.max))
    let evictionSettleAttemptsValue = requireInt(
      .evictionSettleAttempts, min: 1, max: Int(Int32.max))
    let evictionSettleMillisValue = requireInt(.evictionSettleMillis, min: 0, max: Int(Int32.max))
    let preemptionCooldownMillisValue = requireInt(
      .preemptionCooldownMillis, min: 0, max: Int(Int32.max))
    let idleSweepSecondsValue = requireInt(.idleSweepSeconds, min: 1, max: Int(Int32.max))
    let hostShutdownSecondsValue = requireInt(.hostShutdownSeconds, min: 1, max: Int(Int32.max))
    let powerSampleSecondsValue = requireInt(.powerSampleSeconds, min: 1, max: Int(Int32.max))
    let prometheusMetricsValue = requireBool(.prometheusMetrics)

    // An auto-capable key must be defined (present), but a blank value is the
    // explicit way to request "auto" (nil). An unparseable value records a
    // problem; the recorded problem fails the init, so the nil it returns is
    // never read as auto.
    func autoOrParsed<Value>(
      _ key: BrokerConfigKey,
      reason: String,
      parse: (String) -> Value?
    ) -> Value? {
      guard let raw = source.raw(key) else {
        record(key, nil, "must be defined (blank means auto)")
        return nil
      }
      if raw.isEmpty {
        return nil
      }
      guard let parsed = parse(raw) else {
        record(key, raw, reason)
        return nil
      }
      return parsed
    }

    func positiveInt(_ text: String) -> Int? {
      guard let value = Int(text), value > 0 else {
        return nil
      }
      return value
    }

    func positiveDouble(_ text: String) -> Double? {
      guard let value = Double(text), value > 0,
        (1..<Double(Int.max)).contains(value * Double(Self.gigabyte))
      else {
        return nil
      }
      return value
    }

    let embedBatchTokenBudgetValue = autoOrParsed(
      .embedBatchTokenBudget,
      reason: "must be a positive integer or blank for auto",
      parse: positiveInt)
    if let embedSliceTokensValue, let budget = embedBatchTokenBudgetValue,
      embedSliceTokensValue > budget
    {
      record(
        .embedSliceMaxTokens,
        String(embedSliceTokensValue),
        "must not exceed \(BrokerConfigKey.embedBatchTokenBudget.tomlKey) (\(budget))")
    }
    let mlxCacheLimitGBValue = autoOrParsed(
      .mlxCacheLimitGB,
      reason: "must fit in a positive byte count or be blank for auto",
      parse: positiveDouble)

    guard problems.isEmpty,
      let portValue,
      let reserveGB,
      let embeddingConcurrency,
      let embedMaxRowsValue,
      let embedPriorityInputsValue,
      let embedPriorityTokensValue,
      let embedSliceTokensValue,
      let embedPriorityLaneValue,
      let throttlePct,
      let mildPct,
      let resumePct,
      let batteryHighPowerOverrideValue,
      let disableXPC,
      let idleMinutes,
      let embeddingIdleMinutes,
      let admissionMaxWaitersValue,
      let admissionWaitMillisValue,
      let evictionSettleAttemptsValue,
      let evictionSettleMillisValue,
      let preemptionCooldownMillisValue,
      let idleSweepSecondsValue,
      let hostShutdownSecondsValue,
      let powerSampleSecondsValue,
      let prometheusMetricsValue
    else {
      throw BrokerConfigError(problems: problems)
    }

    self.host = resolvedHost
    self.bindHost = resolvedBindHost
    self.port = portValue
    self.reserveBytes = Int64(reserveGB) * Self.gigabyte
    self.embeddingMaxConcurrency = embeddingConcurrency
    self.embedBatchTokenBudget = embedBatchTokenBudgetValue
    self.embedBatchMaxRows = embedMaxRowsValue
    self.embedPriorityMaxInputs = embedPriorityInputsValue
    self.embedPriorityMaxTokens = embedPriorityTokensValue
    self.embedSliceMaxTokens = embedSliceTokensValue
    self.embedPriorityLaneEnabled = embedPriorityLaneValue
    self.mlxCacheLimitGB = mlxCacheLimitGBValue
    self.batteryThrottlePct = throttlePct
    self.batteryMildPct = mildPct
    self.batteryResumePct = resumePct
    self.batteryHighPowerOverride = batteryHighPowerOverrideValue
    self.disableXPC = disableXPC
    self.idleMinutes = idleMinutes
    self.embeddingIdleMinutes = embeddingIdleMinutes
    self.admissionMaxWaiters = admissionMaxWaitersValue
    self.admissionWaitMillis = admissionWaitMillisValue
    self.evictionSettleAttempts = evictionSettleAttemptsValue
    self.evictionSettleMillis = evictionSettleMillisValue
    self.preemptionCooldownMillis = preemptionCooldownMillisValue
    self.idleSweepSeconds = idleSweepSecondsValue
    self.hostShutdownSeconds = hostShutdownSecondsValue
    self.powerSampleSeconds = powerSampleSecondsValue
    self.prometheusMetrics = prometheusMetricsValue
  }
}

// MARK: - TOML loading

public func loadBrokerConfig(from data: Data) throws -> BrokerConfig {
  let defaults: [BrokerConfigKey: String] = [
    .embeddingMaxConcurrency: "1",
    .mlxCacheLimitGB: "",
  ]
  let overrides = try defaults.merging(LMDConfigFile.brokerOverrides(from: data)) { _, value in
    value
  }
  let values = defaultBrokerEnvironment(overrides: overrides)
  return try BrokerConfig(source: EnvironmentConfigSource(environment: values))
}
