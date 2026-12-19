//
//  AvailableMemory.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-31.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

#if canImport(Darwin)
  import Darwin
#endif

private let log = AppLogger.logger(category: "AvailableMemorySensor")

// MARK: - Available memory reading

/// The broker estimates available memory from the kernel's virtual memory counters.
public struct AvailableMemorySnapshot: Sendable, Equatable {
  /// Estimated bytes available for a new allocation.
  public let availableBytes: Int64
  /// Total physical memory installed.
  public let totalBytes: Int64

  public init(availableBytes: Int64, totalBytes: Int64) {
    self.availableBytes = availableBytes
    self.totalBytes = totalBytes
  }
}

/// Estimates available memory through `host_statistics64`.
public enum AvailableMemory {
  /// Supply disjoint page counts. Count each page in only one group.
  public static func availableBytes(
    freePages: Int64,
    inactivePages: Int64,
    speculativePages: Int64,
    purgeablePages: Int64,
    pageSizeBytes: Int64
  ) -> Int64 {
    (freePages + inactivePages + speculativePages + purgeablePages) * pageSizeBytes
  }

  #if canImport(Darwin)
    static func availableBytes(_ stats: vm_statistics64_data_t, pageSizeBytes: Int64) -> Int64 {
      // The kernel counts speculative pages in free_count. Purgeable pages can also
      // appear in inactive_count, and the counters do not identify the overlap.
      availableBytes(
        freePages: Int64(stats.free_count),
        inactivePages: Int64(stats.inactive_count),
        speculativePages: 0,
        purgeablePages: 0,
        pageSizeBytes: pageSizeBytes)
    }

    /// Read kernel counters without estimating availability from the free percentage.
    public static func readKernel() -> AvailableMemorySnapshot? {
      var stats = vm_statistics64_data_t()
      let result = VMStat.readStatistics(into: &stats)
      guard result == KERN_SUCCESS else {
        log.error("available_memory.host_statistics64_failed kr=\(result, privacy: .public)")
        return nil
      }
      let pageSize = Int64(sysconf(_SC_PAGESIZE))
      guard pageSize > 0 else {
        log.error("available_memory.page_size_failed")
        return nil
      }
      return AvailableMemorySnapshot(
        availableBytes: availableBytes(stats, pageSizeBytes: pageSize),
        totalBytes: Int64(ProcessInfo.processInfo.physicalMemory))
    }
  #endif

  /// Use the system free percentage when the kernel cannot supply page counts.
  public static func read() -> AvailableMemorySnapshot {
    let total = Int64(ProcessInfo.processInfo.physicalMemory)

    #if canImport(Darwin)
      if let measured = readKernel() { return measured }
      let freePercent = MemoryPressure.freePercent()
      let approximate = Int64(Double(total) * Double(freePercent) / 100.0)
      log.error("available_memory.fallback_used free_pct=\(freePercent, privacy: .public)")
      return AvailableMemorySnapshot(availableBytes: approximate, totalBytes: total)
    #else
      return AvailableMemorySnapshot(availableBytes: total, totalBytes: total)
    #endif
  }
}
