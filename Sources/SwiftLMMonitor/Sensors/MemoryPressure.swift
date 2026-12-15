//
//  MemoryPressure.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "MemoryPressureSensor")

// MARK: - Memory pressure

public enum MemoryPressure {
  /// Percentage of memory reported as "System-wide memory free".
  public static func freePercent() -> Int {
    var level: UInt32 = 0
    var size = MemoryLayout<UInt32>.size
    guard sysctlbyname("kern.memorystatus_level", &level, &size, nil, 0) == 0 else {
      let code = errno
      log.error("memory_pressure.read_failed errno=\(code, privacy: .public) reporting_zero")
      return 0
    }
    let full: UInt32 = 100
    guard size == MemoryLayout<UInt32>.size, level <= full else {
      log.error(
        "memory_pressure.invalid_level bytes=\(size, privacy: .public) value=\(level, privacy: .public) reporting_zero"
      )
      return 0
    }
    return Int(level)
  }

  public static func parseFreePercent(_ text: String) -> Int {
    for line in text.split(separator: "\n")
    where line.contains("System-wide memory free percentage") {
      let digits = line.filter(\.isNumber)
      return Int(digits) ?? 0
    }
    return 0
  }
}
