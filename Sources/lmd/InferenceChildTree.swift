//
//  InferenceChildTree.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "InferenceChildTree")

/// Track only descendants observed while their parent still has the recorded identity.
struct InferenceChildTree {
  private static let limit = 4_096
  private static let graceSeconds = 5
  private static let interval = DispatchTimeInterval.milliseconds(100)

  private let launch: Process
  private var members: [ChildProcessIdentity]

  init(_ process: Process) {
    launch = process
    let pid = process.processIdentifier
    if let root = ChildProcessIdentity(pid, parent: getpid()), process.isRunning {
      members = [root]
    } else {
      // A short-lived command can finish before Process.run() returns.
      members = []
    }
    log.debug("inference.tree_created pid=\(pid, privacy: .public)")
  }

  mutating func capture() throws {
    if members.isEmpty, launch.isRunning {
      guard let root = ChildProcessIdentity(launch.processIdentifier, parent: getpid()),
        launch.isRunning
      else {
        guard launch.isRunning else { return }
        throw InferenceFailure("Cannot verify the identity of the running QA command.")
      }
      members.append(root)
    }
    members.removeAll { !$0.isCurrent() }
    var seen = Set(members.map(\.pid))
    var index = 0
    while index < members.count {
      let parent = members[index]
      index += 1
      guard parent.isCurrent() else { continue }
      let children = ChildProcessIdentity.children(of: parent.pid)
      guard parent.isCurrent() else { continue }
      for child in children where seen.insert(child.pid).inserted {
        guard members.count < Self.limit else {
          throw InferenceFailure("Inference QA exceeded the child process tracking limit.")
        }
        members.append(child)
      }
    }
  }

  mutating func stop() throws {
    let wakeup = DispatchSemaphore(value: 0)
    let timer = DispatchSource.makeTimerSource()
    timer.schedule(deadline: .now() + Self.interval, repeating: Self.interval)
    timer.setEventHandler { wakeup.signal() }
    timer.resume()
    defer { timer.cancel() }
    for signal in [SIGTERM, SIGKILL] {
      let deadline = DispatchTime.now() + .seconds(Self.graceSeconds)
      var sent = Set<pid_t>()
      repeat {
        // Refresh before signaling the root and after any child has become an orphan.
        do { try capture() } catch {
          log.error(
            "inference.tree_capture_failed error=\(error.localizedDescription, privacy: .public)")
        }
        if members.isEmpty, !launch.isRunning { return }
        for member in members.reversed() where !sent.contains(member.pid) {
          do {
            try Self.signal(member, signal)
            sent.insert(member.pid)
          } catch {
            log.error(
              "inference.child_signal_failed error=\(error.localizedDescription, privacy: .public)")
          }
        }
        if wakeup.wait(timeout: deadline) == .timedOut { break }
      } while DispatchTime.now() < deadline
    }
    let survivors = members.filter { $0.isCurrent() }.map(\.pid)
    guard survivors.isEmpty, !launch.isRunning else {
      throw InferenceFailure("Inference QA could not stop child processes \(survivors).")
    }
  }

  private static func signal(_ member: ChildProcessIdentity, _ number: Int32) throws {
    let pid = member.pid
    guard member.isCurrent() else { return }
    var info = proc_bsdinfo()
    let size = Int32(MemoryLayout<proc_bsdinfo>.size)
    guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
      info.pbi_uid == getuid(), info.pbi_ruid == getuid(), info.pbi_svuid == getuid()
    else {
      guard member.isCurrent() else { return }
      throw InferenceFailure("Cannot verify ownership of child process \(pid).")
    }
    var token = try auditToken(pid)
    guard member.isCurrent() else { return }
    // The kernel checks the process generation again when delivering the signal.
    guard proc_signal_with_audittoken(&token, number) == 0 else {
      let code = errno
      if code == ESRCH { return }
      throw InferenceFailure("Cannot send signal \(number) to child \(pid). System error \(code).")
    }
    log.debug(
      "inference.child_signaled pid=\(pid, privacy: .public) signal=\(number, privacy: .public)")
  }

  private static func auditToken(_ pid: pid_t) throws -> audit_token_t {
    var port = mach_port_t()
    let status = task_name_for_pid(mach_task_self_, pid, &port)
    guard status == KERN_SUCCESS else {
      throw InferenceFailure("Cannot open the task for child \(pid). Mach error \(status).")
    }
    defer { mach_port_deallocate(mach_task_self_, port) }
    var token = audit_token_t()
    let words = MemoryLayout<audit_token_t>.stride / MemoryLayout<integer_t>.stride
    var count = mach_msg_type_number_t(words)
    let result = withUnsafeMutablePointer(to: &token) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: words) { buffer in
        task_info(port, task_flavor_t(TASK_AUDIT_TOKEN), buffer, &count)
      }
    }
    guard result == KERN_SUCCESS, count == words else {
      throw InferenceFailure("Cannot verify child \(pid)'s task generation. Mach error \(result).")
    }
    return token
  }
}
