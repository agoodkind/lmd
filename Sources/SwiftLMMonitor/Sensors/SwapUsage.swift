//
//  SwapUsage.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "SwapSensor")

// MARK: - Swap usage

/// Swap pool sizes with the unit suffix that sysctl reports.
public struct SwapUsageSnapshot: Sendable, Equatable {
  public let used: String
  public let total: String
}

public enum SwapUsage {
  public static func read() -> SwapUsageSnapshot {
    var usage = xsw_usage()
    var size = MemoryLayout<xsw_usage>.size
    let result = sysctlbyname("vm.swapusage", &usage, &size, nil, 0)
    guard result == 0, size == MemoryLayout<xsw_usage>.size else {
      let code = errno
      log.error(
        "swap.read_failed errno=\(code, privacy: .public) bytes=\(size, privacy: .public) reporting_zero_sizes"
      )
      return SwapUsageSnapshot(used: "0", total: "0")
    }
    return snapshot(usage)
  }

  static func snapshot(_ usage: xsw_usage) -> SwapUsageSnapshot {
    let bytesPerMiB = 1_048_576.0
    return SwapUsageSnapshot(
      used: String(format: "%.2fM", Double(usage.xsu_used) / bytesPerMiB),
      total: String(format: "%.2fM", Double(usage.xsu_total) / bytesPerMiB))
  }

  /// Parse raw `vm.swapusage` output. Exposed for tests.
  public static func parse(_ text: String) -> SwapUsageSnapshot {
    var used = "0"
    var total = "0"
    let fields = text.split(separator: " ").map(String.init)
    for (i, f) in fields.enumerated() {
      if f == "used", i + 2 < fields.count { used = fields[i + 2] }
      if f == "total", i + 2 < fields.count { total = fields[i + 2] }
    }
    return SwapUsageSnapshot(used: used, total: total)
  }
}

// MARK: - Swap files

/// Count real swap files on disk under `/private/var/vm`.
public enum SwapFiles {
  public static func count() -> Int {
    guard let contents = try? FileManager.default.contentsOfDirectory(atPath: "/private/var/vm")
    else {
      return 0
    }
    return contents.filter { $0.hasPrefix("swapfile") }.count
  }
}

// MARK: - Load average

public enum LoadAverage {
  public static func oneMinute() -> Double {
    var value = 0.0
    guard getloadavg(&value, 1) == 1 else {
      log.error("load_average.read_failed reporting_zero")
      return 0
    }
    return roundedLoad(value)
  }

  static func roundedLoad(_ value: Double) -> Double {
    let hundredths = 100.0
    return (value * hundredths).rounded(.toNearestOrEven) / hundredths
  }

  public static func parseOneMinute(_ text: String) -> Double {
    let fields = text.split(separator: " ").map(String.init)
    guard fields.count >= 2 else { return 0 }
    return Double(fields[1]) ?? 0
  }
}
