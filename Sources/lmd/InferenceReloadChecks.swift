//
//  InferenceReloadChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "InferenceReloadChecks")

enum InferenceReloadChecks {
  private static let reloadTimeoutSeconds = 15
  private static let portTimeoutSeconds = 25
  private static let pollInterval = DispatchTimeInterval.seconds(1)

  static func run(context: InferenceContext, broker: InferenceBroker) async throws {
    let path = broker.work.appendingPathComponent("data/config.toml")
    let originalPID = try pid(broker)
    let settings = try String(contentsOf: path, encoding: .utf8) + "\nidle_minutes = 19\n"
    try Data(settings.utf8).write(to: path, options: .atomic)
    try await awaitReload(pid: originalPID, config: path, context: context)
    let samePID = try pid(broker) == originalPID
    try context.require(
      samePID, "The isolated broker restarted during a live configuration reload.")
    _ = try await context.request("/health", label: "after-live-reload")

    let port = try InferenceBroker.allocatePort()
    let updated = settings.replacingOccurrences(
      of: "port = \(broker.port)\n", with: "port = \(port)\n")
    try context.require(updated != settings, "The isolated broker port did not change.")
    try Data(updated.utf8).write(to: path, options: .atomic)
    guard let endpoint = URL(string: "http://localhost:\(port)") else {
      throw InferenceFailure("Cannot construct the replacement broker address.")
    }
    let relocated = InferenceContext(
      fixtures: context.fixtures, endpoint: endpoint, evidence: context.evidence)
    try await LMDInferenceQACommand.waitForHealth(
      relocated, label: "after-port-reload", budget: .seconds(portTimeoutSeconds))
    try refused(port: broker.port, family: AF_INET)
    try refused(port: broker.port, family: AF_INET6)
    try Data(settings.utf8).write(to: path, options: .atomic)
    try await LMDInferenceQACommand.waitForHealth(
      context, label: "after-port-restoration", budget: .seconds(portTimeoutSeconds))
    log.info("inference.reload_verified port=\(port, privacy: .public)")
  }

  private static func pid(_ broker: InferenceBroker) throws -> Int {
    log.debug("inference.reading_broker_pid label=\(broker.label, privacy: .public)")
    let command = URL(fileURLWithPath: "/bin/launchctl")
    let bytes = try InferenceProcess.run(command, ["print", "\(broker.domain)/\(broker.label)"])
    guard let text = String(bytes: bytes, encoding: .utf8),
      let line = text.split(separator: "\n").first(where: { line in
        line.trimmingCharacters(in: .whitespaces).hasPrefix("pid = ")
      }),
      let value = line.split(separator: " ").last.flatMap({ Int($0) })
    else { throw InferenceFailure("Cannot read the isolated broker PID.") }
    return value
  }

  private static func awaitReload(pid: Int, config: URL, context: InferenceContext) async throws {
    log.debug("inference.waiting_for_reload pid=\(pid, privacy: .public)")
    let clock = ContinuousClock()
    let deadline = clock.now + .seconds(reloadTimeoutSeconds)
    let query = "processIdentifier == \(pid) AND category == \"ConfigReload\""
    let output = context.evidence.appendingPathComponent("live-reload.log")
    for await _ in InferenceProcess.ticks(every: pollInterval) {
      let data = try InferenceProcess.run(
        URL(fileURLWithPath: "/usr/bin/log"),
        ["show", "--last", "1m", "--predicate", query],
        output: output)
      if let text = String(bytes: data, encoding: .utf8),
        text.contains("config.reloaded path=\(config.path)")
      {
        return
      }
      if clock.now >= deadline { break }
    }
    throw InferenceFailure("The isolated broker did not report a live configuration reload.")
  }

  private static func refused(port: UInt16, family: Int32) throws {
    let descriptor = socket(family, SOCK_STREAM, 0)
    guard descriptor >= 0 else {
      throw InferenceFailure("Cannot open loopback socket. Error \(errno).")
    }
    defer { Darwin.close(descriptor) }
    let outcome: Int32
    if family == AF_INET {
      var address = sockaddr_in()
      address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
      address.sin_family = sa_family_t(family)
      address.sin_port = port.bigEndian
      address.sin_addr.s_addr = inet_addr("127.0.0.1")
      outcome = connectAddress(descriptor, address)
    } else {
      var address = sockaddr_in6()
      address.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
      address.sin6_family = sa_family_t(family)
      address.sin6_port = port.bigEndian
      address.sin6_addr = in6addr_loopback
      outcome = connectAddress(descriptor, address)
    }
    guard outcome == -1, errno == ECONNREFUSED else {
      throw InferenceFailure("The old broker port did not refuse connections for family \(family).")
    }
  }

  private static func connectAddress<Address>(_ descriptor: Int32, _ address: Address) -> Int32 {
    let size = socklen_t(MemoryLayout<Address>.size)
    return withUnsafePointer(to: address) { pointer in
      pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddr in
        Darwin.connect(descriptor, sockaddr, size)
      }
    }
  }
}
