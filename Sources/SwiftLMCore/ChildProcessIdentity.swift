//
//  ChildProcessIdentity.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "ChildProcessIdentity")

/// Check the start time before sampling or stopping a process that may have reused a PID.
public struct ChildProcessIdentity: Sendable {
  public let pid: pid_t
  private let seconds: UInt64
  private let microseconds: UInt64
  private let owner: uid_t

  public init?(_ pid: pid_t, parent: pid_t? = nil) {
    guard pid > 0 else { return nil }
    var info = proc_bsdinfo()
    let size = Int32(MemoryLayout<proc_bsdinfo>.size)
    guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
      parent == nil || parent == pid_t(info.pbi_ppid)
    else { return nil }
    self.pid = pid
    seconds = info.pbi_start_tvsec
    microseconds = info.pbi_start_tvusec
    owner = info.pbi_uid
  }

  public func isCurrent(parent: pid_t? = nil) -> Bool {
    guard let current = Self(pid, parent: parent) else { return false }
    return seconds == current.seconds && microseconds == current.microseconds
      && owner == current.owner
  }

  public static func children(of parent: pid_t) -> [Self] {
    let count = proc_listchildpids(parent, nil, 0)
    guard count > 0 else { return [] }
    var pids = [pid_t](repeating: 0, count: Int(count))
    let size = Int32(pids.count * MemoryLayout<pid_t>.stride)
    let found = proc_listchildpids(parent, &pids, size)
    guard found >= 0 else {
      let code = errno
      log.error(
        "children.list_failed parent=\(parent, privacy: .public) errno=\(code, privacy: .public)"
      )
      return []
    }
    return pids.prefix(Int(found)).compactMap { Self($0, parent: parent) }
  }

  public func orphanedModelName(executables: Set<String>) -> String? {
    guard owner == geteuid() else { return nil }
    let pathMultiplier = 4
    let capacity = pathMultiplier * Int(MAXPATHLEN)
    var path = [UInt8](repeating: 0, count: capacity)
    let length = proc_pidpath(pid, &path, UInt32(capacity))
    guard length > 0 else { return nil }
    guard let executable = String(bytes: path.prefix(Int(length)), encoding: .utf8),
      let name = Self.modelName(at: executable, executables: executables), isCurrent(parent: 1)
    else { return nil }
    return name
  }

  static func modelName(at path: String, executables: Set<String>) -> String? {
    guard executables.contains(path) else { return nil }
    let name = URL(fileURLWithPath: path).lastPathComponent
    return name == "SwiftLM" || name == "lmd-model-host" ? name : nil
  }
}
