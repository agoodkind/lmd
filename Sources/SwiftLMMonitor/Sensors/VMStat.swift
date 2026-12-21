//
//  VMStat.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "VMStatSensor")

// MARK: - VM stat reading

/// Virtual memory counters in the units that vm_stat reports.
public struct VMStatSnapshot: Sendable, Equatable {
  public var pageouts: Int64
  public var pageins: Int64
  public var compressions: Int64
  public var decompressions: Int64
  public var pagesCompressed: Int64
  public var pagesFree: Int64
  public var pagesActive: Int64
  public var pagesInactive: Int64
  public var pagesWired: Int64
}

public enum VMStat {
  static func readStatistics(into stats: inout vm_statistics64_data_t) -> kern_return_t {
    let host = mach_host_self()
    defer {
      let result = mach_port_deallocate(mach_task_self_, host)
      if result != KERN_SUCCESS {
        log.error("vm_stat.host_release_failed kr=\(result, privacy: .public)")
      }
    }
    var count = mach_msg_type_number_t(
      MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
    return withUnsafeMutablePointer(to: &stats) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { buffer in
        host_statistics64(host, HOST_VM_INFO64, buffer, &count)
      }
    }
  }

  public static func read() -> VMStatSnapshot {
    var stats = vm_statistics64_data_t()
    let result = readStatistics(into: &stats)
    guard result == KERN_SUCCESS else {
      log.error("vm_stat.read_failed kr=\(result, privacy: .public) reporting_zero_counters")
      return snapshot(vm_statistics64_data_t())
    }
    return snapshot(stats)
  }

  static func snapshot(_ stats: vm_statistics64_data_t) -> VMStatSnapshot {
    // The kernel includes speculative pages in free_count. vm_stat lists them separately.
    VMStatSnapshot(
      pageouts: Int64(clamping: stats.pageouts),
      pageins: Int64(clamping: stats.pageins),
      compressions: Int64(clamping: stats.compressions),
      decompressions: Int64(clamping: stats.decompressions),
      pagesCompressed: Int64(clamping: stats.total_uncompressed_pages_in_compressor),
      pagesFree: Int64(stats.free_count) - Int64(stats.speculative_count),
      pagesActive: Int64(stats.active_count),
      pagesInactive: Int64(stats.inactive_count),
      pagesWired: Int64(stats.wire_count))
  }

  /// Parse raw vm_stat output. Exposed for tests.
  public static func parse(_ text: String) -> VMStatSnapshot {
    func field(_ name: String) -> Int64 {
      for line in text.split(separator: "\n") where line.contains(name) {
        let after = line.split(separator: ":").last.map(String.init) ?? ""
        let digits = after.filter(\.isNumber)
        return Int64(digits) ?? 0
      }
      return 0
    }
    return VMStatSnapshot(
      pageouts: field("Pageouts"),
      pageins: field("Pageins"),
      compressions: field("Compressions"),
      decompressions: field("Decompressions"),
      pagesCompressed: field("Pages stored in compressor"),
      pagesFree: field("Pages free"),
      pagesActive: field("Pages active"),
      pagesInactive: field("Pages inactive"),
      pagesWired: field("Pages wired down")
    )
  }
}
