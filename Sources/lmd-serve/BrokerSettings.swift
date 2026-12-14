//
//  BrokerSettings.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-06.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Dispatch
import Foundation
import LMDServeSupport
import ServiceLifecycle
import SwiftLMRuntime
import Synchronization

private let log = AppLogger.logger(category: "ConfigReload")
private let configArgumentCount = 2

final class BrokerSettings: Sendable {
  private let settings: Mutex<BrokerConfig>
  private let restart = Mutex<Data?>(nil)
  private let requests = DispatchGroup()

  init(_ settings: BrokerConfig) {
    self.settings = Mutex(settings)
  }

  var current: BrokerConfig { settings.withLock { $0 } }
  var restartData: Data? { restart.withLock { $0 } }
  var isRestarting: Bool { restart.withLock { $0 != nil } }

  func beginRequest() -> Bool {
    restart.withLock { restart in
      guard restart == nil else { return false }
      requests.enter()
      return true
    }
  }

  func endRequest() { requests.leave() }

  func continueRequest(_ work: @escaping @Sendable () async -> Void) {
    requests.enter()
    Task {
      defer { endRequest() }
      await work()
    }
  }

  func requestRestart(with data: Data) {
    restart.withLock { $0 = data }
  }

  func waitForRequests() async {
    await withCheckedContinuation { continuation in
      requests.notify(queue: .global()) { continuation.resume() }
    }
  }

  func applyLiveSettings(_ next: BrokerConfig) -> Bool {
    settings.withLock { current in
      guard current.canApplyLive(next) else { return false }
      current = next
      return true
    }
  }
}

// MARK: - BrokerConfigStartup

struct BrokerConfigStartup {
  let url: URL
  let arguments: [String]
  let inheritedConfig: FileHandle?

  init(arguments: [String]) throws {
    var arguments = arguments
    if arguments.count >= configArgumentCount,
      arguments[arguments.count - configArgumentCount] == "--reload-fd",
      let fd = Int32(arguments.last ?? ""), fd > STDERR_FILENO
    {
      inheritedConfig = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
      arguments.removeLast(configArgumentCount)
    } else {
      inheritedConfig = nil
    }
    self.arguments = arguments
    if arguments.isEmpty {
      url = LMDConfigFile.defaultURL
    } else {
      guard arguments.count == configArgumentCount,
        arguments[0] == "--config", !arguments[1].isEmpty
      else {
        throw ConfigReloadError.usage
      }
      url = URL(fileURLWithPath: arguments[1])
    }
  }

  func read() throws -> Data {
    try LMDConfigFile.read(url, allowMissing: arguments.isEmpty)
  }

  func readInitial() throws -> Data {
    if let inheritedConfig {
      defer { closeConfigHandle(inheritedConfig) }
      return try inheritedConfig.readToEnd() ?? Data()
    }
    return try read()
  }
}

func watchBrokerConfig(
  startup: BrokerConfigStartup, initial: Data, settings: BrokerSettings, services: ServiceGroup
) async {
  // Reopen by path on each tick to pick up atomic editor saves and file creation.
  var observed = initial
  for await _ in brokerTicks(everySeconds: 1) {
    do {
      let data = try startup.read()
      guard data != observed else { continue }
      observed = data
      let candidate = try loadBrokerConfig(from: data)
      _ = try FanCoordinatorConfig.load(from: data)
      guard FileManager.default.isExecutableFile(atPath: candidate.swiftlmBinary) else {
        throw ConfigReloadError.binary(candidate.swiftlmBinary)
      }
      if settings.applyLiveSettings(candidate) {
        log.notice("config.reloaded path=\(startup.url.path, privacy: .public)")
        continue
      }
      if settings.current.port != candidate.port { try verifyBrokerPort(candidate.port) }
      settings.requestRestart(with: data)
      await EventBus.shared.finishSubscriptions()
      await services.triggerGracefulShutdown()
      return
    } catch {
      let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
      log.error(
        "config.reload_rejected path=\(startup.url.path, privacy: .public) error=\(message, privacy: .public)"
      )
    }
  }
}

func brokerTicks(everySeconds seconds: Int) -> AsyncStream<Void> {
  AsyncStream(bufferingPolicy: .bufferingNewest(1)) { continuation in
    let timer = DispatchSource.makeTimerSource(queue: .global())
    timer.schedule(deadline: .now() + .seconds(seconds), repeating: .seconds(seconds))
    timer.setEventHandler { continuation.yield(()) }
    continuation.onTermination = { _ in timer.cancel() }
    timer.resume()
  }
}

private func verifyBrokerPort(_ port: Int) throws {
  let socketFD = socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP)
  guard socketFD >= 0 else { throw ConfigReloadError.port(port, errno) }
  defer { close(socketFD) }
  var address = sockaddr_in6()
  address.sin6_family = sa_family_t(AF_INET6)
  address.sin6_port = in_port_t(port).bigEndian
  address.sin6_addr = in6addr_loopback
  let result = withUnsafePointer(to: &address) { address in
    address.withMemoryRebound(to: sockaddr.self, capacity: 1) { socketAddress in
      bind(socketFD, socketAddress, socklen_t(MemoryLayout<sockaddr_in6>.size))
    }
  }
  guard result == 0 else { throw ConfigReloadError.port(port, errno) }
}

func restartBroker(arguments: [String], config: Data) throws {
  // Pass the accepted snapshot across exec even if another save occurs during drain.
  let path = FileManager.default.temporaryDirectory.appendingPathComponent("lmd-reload.XXXXXX")
  var template = path.path.utf8CString
  let fd = template.withUnsafeMutableBufferPointer { path in
    guard let pointer = path.baseAddress else { return Int32(-1) }
    return mkstemp(pointer)
  }
  guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
  let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
  defer { closeConfigHandle(handle) }
  let unlinkResult = template.withUnsafeBufferPointer { path in
    guard let pointer = path.baseAddress else { return Int32(-1) }
    return unlink(pointer)
  }
  guard unlinkResult == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
  try handle.write(contentsOf: config)
  try handle.seek(toOffset: 0)

  let command = [CommandLine.arguments[0]] + arguments + ["--reload-fd", String(fd)]
  var argv = command.map { strdup($0) }
  defer {
    for argument in argv { free(argument) }
  }
  guard argv.allSatisfy({ $0 != nil }) else { throw POSIXError(.ENOMEM) }
  argv.append(nil)
  guard let executable = Bundle.main.executableURL?.path else {
    throw ConfigReloadError.executable
  }
  let status: Int32 = argv.withUnsafeMutableBufferPointer { buffer in
    guard let argvPointer = buffer.baseAddress else { return 0 }
    return execv(executable, argvPointer)
  }
  if status == -1 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}

private func closeConfigHandle(_ handle: FileHandle) {
  do {
    try handle.close()
  } catch {
    log.error("config.snapshot_close_failed error=\(error.localizedDescription, privacy: .public)")
  }
}

// MARK: - ConfigReloadError

private enum ConfigReloadError: LocalizedError {
  case binary(String)
  case executable
  case port(Int, Int32)
  case usage

  var errorDescription: String? {
    switch self {
    case .usage: return "Usage: lmd-serve [--config /path/to/config.toml]"
    case .binary(let path):
      return "\(BrokerConfigKey.swiftlmBinary.tomlKey) is not executable at \(path)"
    case let .port(port, error):
      return "Cannot bind broker port \(port): \(String(cString: strerror(error)))"
    case .executable: return "Cannot determine the lmd-serve executable path"
    }
  }
}
