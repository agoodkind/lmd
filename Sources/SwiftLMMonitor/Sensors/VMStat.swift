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

}
