//
//  OrphanedModelProcesses.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "OrphanedModelProcesses")

public enum OrphanedModelProcesses {
  private static let launchdPID: pid_t = 1

  /// A broker that exits unexpectedly leaves its helpers under launchd.
  public static func visitAll(_ visit: (pid_t, String) -> Void) {
    visitAll(in: children(of: launchdPID), inspect: processInfo, visit)
  }

  static func visitAll(
    in pids: [pid_t],
    inspect: (pid_t) -> (parent: pid_t, path: String)?,
    _ visit: (pid_t, String) -> Void
  ) {
    for pid in pids where pid > launchdPID {
      guard let info = inspect(pid), info.parent == launchdPID else { continue }
      let name = (info.path as NSString).lastPathComponent
      guard name == "SwiftLM" || name == "lmd-model-host" else { continue }
      visit(pid, info.path)
    }
  }

  static func children(of parent: pid_t) -> [pid_t] {
    let growthFactor: Int32 = 2
    var capacity = proc_listchildpids(parent, nil, 0)
    while capacity > 0 {
      var pids = [pid_t](repeating: 0, count: Int(capacity))
      // libproc takes the buffer size in bytes and returns the number of PIDs.
      let count = pids.withUnsafeMutableBytes { buffer in
        proc_listchildpids(parent, buffer.baseAddress, Int32(buffer.count))
      }
      guard count >= 0 else { break }
      if count < capacity { return Array(pids.prefix(Int(count))) }
      capacity *= growthFactor
    }
    let code = errno
    log.error("reaper.list_failed errno=\(code, privacy: .public)")
    return []
  }

  static func processInfo(_ pid: pid_t) -> (parent: pid_t, path: String)? {
    var info = proc_bsdinfo()
    let size = Int32(MemoryLayout<proc_bsdinfo>.size)
    guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
      info.pbi_uid == geteuid()
    else { return nil }

    // Swift cannot import the PROC_PIDPATHINFO_MAXSIZE macro.
    let pathSizeMultiplier = 4
    let maxPathSize = pathSizeMultiplier * Int(MAXPATHLEN)
    var path = [UInt8](repeating: 0, count: maxPathSize)
    let length = proc_pidpath(pid, &path, UInt32(path.count))
    guard length > 0, let executable = String(bytes: path.prefix(Int(length)), encoding: .utf8)
    else { return nil }
    return (pid_t(info.pbi_ppid), executable)
  }
}
