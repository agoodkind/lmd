//
//  InferenceBroker.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation

private let log = AppLogger.logger(category: "InferenceBroker")

struct InferenceBuild: Sendable {
  let root: URL
  let products: URL

  init(root: URL, work: URL, configuration: String) throws {
    self.root = root
    let source = root.appending(path: "Products/Build/\(configuration)")
    // launchd must be able to open both the broker and its helpers on the test volume.
    products = work.appending(component: configuration, directoryHint: .isDirectory)
    try FileManager.default.copyItem(at: source, to: products)
    let path = products.path
    log.debug("inference.products_staged path=\(path, privacy: .public)")
  }
}

// MARK: - InferenceBroker

struct InferenceBroker: Sendable {
  let root: URL
  let work: URL
  let products: URL
  let label: String
  let port: UInt16

  var home: URL { work.appendingPathComponent("home", isDirectory: true) }
  var catalog: URL { home.appendingPathComponent(".lmstudio/models", isDirectory: true) }
  // launchd cannot open standard error on a removable volume.
  var standardError: URL { URL.libraryDirectory.appending(path: "Logs/\(label).stderr") }
  var domain: String { "gui/\(getuid())" }
  var controlService: String { "io.goodkind.lmd.control.test.\(identity)" }
  var hostService: String { "io.goodkind.lmd.host.test.\(identity)" }
  private let identity: String

  init(build: InferenceBuild, work: URL) throws {
    root = build.root
    self.work = work
    products = build.products
    identity = UUID().uuidString.lowercased()
    label = "io.goodkind.lmd.serve.test.\(identity)"
    port = try Self.allocatePort()
  }

  func start() throws {
    let data = work.appendingPathComponent("data", isDirectory: true)
    try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true)
    let server = try executable("lmd-serve")
    _ = try executable("lmd-model-host")
    let swiftLM = try executable("swiftlm/SwiftLM")
    let config = data.appendingPathComponent("config.toml")
    let quoted = try Self.quote(swiftLM.path)
    let dataPath = try Self.quote(data.path)
    let contents = """
      [broker]
      host = "localhost"
      port = \(port)
      data_dir = \(dataPath)
      swiftlm_binary = \(quoted)
      reserve_gb = 20
      chat_max_concurrency = 8
      battery_throttle_pct = 0
      battery_mild_pct = 1
      battery_resume_pct = 2
      battery_highpower_override = true
      macmon_binary = ""
      usage_enabled = false
      sample_interval = 1
      """
    try Data(contents.utf8).write(to: config)
    let plist = work.appendingPathComponent("broker.plist")
    try renderPlist(server: server, config: config).write(to: plist)
    _ = try InferenceProcess.run(URL(fileURLWithPath: "/usr/bin/plutil"), ["-lint", plist.path])
    _ = try InferenceProcess.run(Self.launchctl, ["bootstrap", domain, plist.path])
    log.notice("inference.broker_started label=\(label, privacy: .public)")
  }

  func stop() throws {
    log.debug("inference.broker_stopping label=\(label, privacy: .public)")
    let process = Process()
    process.executableURL = Self.launchctl
    process.arguments = ["bootout", "\(domain)/\(label)"]
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
      throw InferenceFailure("Cannot stop the isolated broker \(label).")
    }
  }

  func context(fixtures: URL, evidence: URL) throws -> InferenceContext {
    guard let endpoint = URL(string: "http://localhost:\(port)") else {
      throw InferenceFailure("Invalid isolated broker port.")
    }
    return InferenceContext(fixtures: fixtures, endpoint: endpoint, evidence: evidence)
  }

  var serviceTarget: String { "\(domain)/\(label)" }

  func isLoaded() throws -> Bool {
    log.debug("inference.broker_probe_started label=\(label, privacy: .public)")
    let missingService: Int32 = 113
    let query = Process()
    query.executableURL = Self.launchctl
    query.arguments = ["print", serviceTarget]
    query.standardOutput = FileHandle.nullDevice
    query.standardError = FileHandle.nullDevice
    try query.run()
    query.waitUntilExit()
    guard query.terminationReason == .exit else {
      throw InferenceFailure("The launchd status probe terminated for \(label).")
    }
    switch query.terminationStatus {
    case 0: return true
    case missingService: return false
    default:
      throw InferenceFailure(
        "Cannot confirm the isolated broker's state. Launchd returned status \(query.terminationStatus) for \(label)."
      )
    }
  }

  func waitForDeregistration() throws {
    log.debug("inference.waiting_for_deregistration label=\(label, privacy: .public)")
    let interval = DispatchTimeInterval.milliseconds(100)
    let timeoutSeconds = 10
    let deadline = DispatchTime.now() + .seconds(timeoutSeconds)
    let ticks = DispatchSemaphore(value: 0)
    let timer = DispatchSource.makeTimerSource()
    timer.schedule(deadline: .now() + interval, repeating: interval)
    timer.setEventHandler { ticks.signal() }
    timer.resume()
    defer { timer.cancel() }
    while try isLoaded() {
      guard DispatchTime.now() < deadline, ticks.wait(timeout: deadline) == .success else {
        throw InferenceFailure(
          "Launchd did not unregister the isolated broker \(label) before the deadline.")
      }
    }
  }

  private static let launchctl = URL(fileURLWithPath: "/bin/launchctl")

  private func executable(_ name: String) throws -> URL {
    let path = products.appendingPathComponent(name)
    guard FileManager.default.isExecutableFile(atPath: path.path) else {
      throw InferenceFailure("Build the selected configuration to create \(path.path).")
    }
    return path
  }

  private static func quote(_ value: String) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .withoutEscapingSlashes
    guard let encoded = String(bytes: try encoder.encode(value), encoding: .utf8) else {
      throw InferenceFailure("Cannot encode the broker path.")
    }
    return encoded
  }

  private func renderPlist(server: URL, config: URL) throws -> Data {
    let path = root.appendingPathComponent("deploy/io.goodkind.lmd.serve.test.plist.template")
    var template = try String(contentsOf: path, encoding: .utf8)
    let values = [
      "LABEL": label, "CONTROL_SERVICE": controlService, "HOST_SERVICE": hostService,
      "LMD_SERVE_PATH": server.path, "LMD_CONFIG_PATH": config.path,
      "OTEL_EXPORTER_OTLP_ENDPOINT": "", "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
      "OTEL_METRIC_EXPORT_INTERVAL": "2000",
      "STDERR_LOG": standardError.path,
    ]
    for (key, value) in values {
      template = template.replacingOccurrences(of: "{{\(key)}}", with: Self.xml(value))
    }
    let environmentKey = "<key>LMD_HOST_SERVICE</key>"
    guard let range = template.range(of: environmentKey), !template.contains("{{") else {
      throw InferenceFailure("The isolated broker template is missing environment fields.")
    }
    let extra = ["HOME", "CFFIXED_USER_HOME", "TMPDIR"].map { key in
      let location = key == "TMPDIR" ? InferenceProcess.scratch.path : home.path
      return "<key>\(key)</key><string>\(Self.xml(location))</string>"
    }
    template.replaceSubrange(range, with: extra.joined() + environmentKey)
    return Data(template.utf8)
  }

  private static func xml(_ value: String) -> String {
    value
      .replacingOccurrences(of: "&", with: "&amp;")
      .replacingOccurrences(of: "<", with: "&lt;")
      .replacingOccurrences(of: ">", with: "&gt;")
  }

  static func allocatePort() throws -> UInt16 {
    let attempts = 8
    for _ in 0..<attempts {
      if let availablePort = try probeLoopbackPort() { return availablePort }
    }
    throw InferenceFailure("Cannot allocate a port available on both loopback addresses.")
  }

  private static func probeLoopbackPort() throws -> UInt16? {
    let descriptor = socket(AF_INET, SOCK_STREAM, 0)
    guard descriptor >= 0 else {
      throw InferenceFailure("Cannot open a loopback socket. System error \(errno).")
    }
    defer { Darwin.close(descriptor) }
    var address = sockaddr_in()
    var length = socklen_t(MemoryLayout<sockaddr_in>.size)
    address.sin_len = UInt8(length)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_addr.s_addr = inet_addr("127.0.0.1")
    try withUnsafeMutablePointer(to: &address) { pointer in
      try pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { endpoint in
        guard Darwin.bind(descriptor, endpoint, length) == 0,
          getsockname(descriptor, endpoint, &length) == 0
        else { throw InferenceFailure("Cannot allocate a loopback port. System error \(errno).") }
      }
    }
    let descriptor6 = socket(AF_INET6, SOCK_STREAM, 0)
    guard descriptor6 >= 0 else {
      throw InferenceFailure("Cannot open an IPv6 loopback socket. System error \(errno).")
    }
    defer { Darwin.close(descriptor6) }
    var address6 = sockaddr_in6()
    let length6 = socklen_t(MemoryLayout<sockaddr_in6>.size)
    address6.sin6_len = UInt8(length6)
    address6.sin6_family = sa_family_t(AF_INET6)
    address6.sin6_port = address.sin_port
    address6.sin6_addr = in6addr_loopback
    let result = withUnsafePointer(to: address6) { pointer in
      pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { endpoint in
        Darwin.bind(descriptor6, endpoint, length6)
      }
    }
    if result == 0 { return UInt16(bigEndian: address.sin_port) }
    let failure = errno
    guard failure == EADDRINUSE else {
      throw InferenceFailure("Cannot bind the IPv6 loopback socket. System error \(failure).")
    }
    log.debug(
      "inference.loopback_port_busy port=\(UInt16(bigEndian: address.sin_port), privacy: .public)")
    return nil
  }
}
