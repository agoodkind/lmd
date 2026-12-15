//
//  SensorSampler.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//
//  The broker records one sample per interval in memory.jsonl.

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "SensorSampler")

public final class SensorSampler: @unchecked Sendable {
  public struct Config {
    /// Directory under which `memory.jsonl` and `sensor.pid` live.
    public var baseDir: String
    /// Interval between samples. 15s matches the historical swiftmon default.
    public var intervalSeconds: Double
    /// macmon HTTP port. Reused if already bound.
    public var macmonPort: Int
    /// Absolute path to the `macmon` binary. Nil disables macmon.
    public var macmonBinary: String?

    public init(
      baseDir: String,
      intervalSeconds: Double = 15,
      macmonPort: Int = 8_765,
      macmonBinary: String? = "/opt/homebrew/bin/macmon"
    ) {
      self.baseDir = baseDir
      self.intervalSeconds = intervalSeconds
      self.macmonPort = macmonPort
      self.macmonBinary = macmonBinary
    }
  }

  private let config: Config
  private var macmonProcess: Process?
  private let isoFmt: ISO8601DateFormatter = {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime]
    return f
  }()

  public init(config: Config) {
    self.config = config
  }

  /// Start the background sampling loop. Safe to call once per process.
  public func start() {
    log.notice(
      "sampler.starting interval_s=\(self.config.intervalSeconds, privacy: .public) base_dir=\(self.config.baseDir, privacy: .public)"
    )
    startMacmonIfNeeded()
    Task.detached(priority: .utility) { [weak self] in
      await self?.loop()
    }
  }

  private func loop() async {
    while true {
      autoreleasepool { self.sampleOnce() }
      let ns = UInt64(config.intervalSeconds * 1_000_000_000)
      try? await Task.sleep(nanoseconds: ns)
    }
  }

  // MARK: - macmon lifecycle

  private func macmonIsResponding() -> Bool {
    guard let url = URL(string: "http://localhost:\(config.macmonPort)/json") else { return false }
    let sem = DispatchSemaphore(value: 0)
    let ok = SensorSamplerMutableBox(false)
    var req = URLRequest(url: url, timeoutInterval: 0.8)
    req.httpMethod = "GET"
    let t = URLSession.shared.dataTask(with: req) { data, _, _ in
      defer { sem.signal() }
      if let d = data, !d.isEmpty { ok.value = true }
    }
    t.resume()
    _ = sem.wait(timeout: .now() + 1.0)
    return ok.value
  }

  private func startMacmonIfNeeded() {
    guard let binary = config.macmonBinary else { return }
    if macmonIsResponding() {
      log.info("macmon.reusing port=\(self.config.macmonPort, privacy: .public)")
      return
    }
    let p = Process()
    p.launchPath = binary
    p.arguments = ["serve", "--port", "\(config.macmonPort)", "-i", "2000"]
    p.standardOutput = FileHandle(forWritingAtPath: "/dev/null")
    p.standardError = FileHandle(forWritingAtPath: "/dev/null")
    do {
      try p.run()
      macmonProcess = p
      Thread.sleep(forTimeInterval: 1.5)
      log.notice(
        "macmon.started pid=\(p.processIdentifier, privacy: .public) port=\(self.config.macmonPort, privacy: .public)"
      )
    } catch {
      log.error("macmon.start_failed error=\(String(describing: error), privacy: .public)")
    }
  }

  // MARK: - Signed battery reader (ioreg-backed)

  private func readBatteryWattsSigned() -> Double? {
    let text = runCommandCaptureOut("/usr/sbin/ioreg", args: ["-rn", "AppleSmartBattery"])
    if text.isEmpty { return nil }
    var mA: Int64?
    var mV: Int64?
    for raw in text.split(separator: "\n") {
      let line = String(raw)
      if line.contains("\"InstantAmperage\""),
        let r = line.range(of: #"=\s*(\d+)"#, options: .regularExpression)
      {
        let s = String(line[r]).replacingOccurrences(of: "=", with: "").trimmingCharacters(
          in: .whitespaces)
        if let n = UInt64(s) { mA = Int64(bitPattern: n) }
      }
      if line.contains("\"Voltage\""), !line.contains("Pack"), !line.contains("Cell"),
        let r = line.range(of: #"=\s*(\d+)"#, options: .regularExpression)
      {
        let s = String(line[r]).replacingOccurrences(of: "=", with: "").trimmingCharacters(
          in: .whitespaces)
        mV = Int64(s)
      }
    }
    guard let a = mA, let v = mV else { return nil }
    return (Double(a) * Double(v)) / 1_000_000
  }

  // MARK: - One sample pass

  private func sampleOnce() {
    let timestamp = isoFmt.string(from: Date())
    let vm = VMStat.read()
    let swap = SwapUsage.read()
    let pressure = MemoryPressure.freePercent()
    let swapFiles = SwapFiles.count()
    let load = LoadAverage.oneMinute()
    let battery = Battery.read()
    let mac = MacmonClient(port: config.macmonPort).fetch()

    let sample: [String: Any] = [
      "ts": timestamp,
      "source": "lmd-serve",
      "pageouts": vm.pageouts,
      "pageins": vm.pageins,
      "compressions": vm.compressions,
      "decompressions": vm.decompressions,
      "pages_compressed": vm.pagesCompressed,
      "pages_free": vm.pagesFree,
      "pages_active": vm.pagesActive,
      "pages_inactive": vm.pagesInactive,
      "pages_wired": vm.pagesWired,
      "swap_used": swap.used,
      "swap_total": swap.total,
      "pressure_free_pct": pressure,
      "swap_files": swapFiles,
      "load1": load,
      "batt_pct": battery.percent,
      "ac_state": battery.acState,
      "batt_watts_signed": readBatteryWattsSigned() ?? 0,
      "power_source": battery.source,
      "cpu_temp_c": mac.cpuTempC,
      "gpu_temp_c": mac.gpuTempC,
      "cpu_pct": mac.cpuPercent,
      "gpu_pct": mac.gpuPercent,
      "cpu_power_w": mac.cpuPowerW,
      "gpu_power_w": mac.gpuPowerW,
      "ane_power_w": mac.anePowerW,
      "sys_power_w": mac.systemPowerW,
      "ram_used_gb": mac.ramUsedGB,
    ]

    writeSample(sample)

    log.debug(
      "monitor.sampled cpu_c=\(mac.cpuTempC, privacy: .public) gpu_c=\(mac.gpuTempC, privacy: .public) batt_w=\(self.readBatteryWattsSigned() ?? 0, privacy: .public)"
    )
  }

  private func writeSample(_ sample: [String: Any]) {
    let outPath = "\(config.baseDir)/memory.jsonl"
    guard let data = try? JSONSerialization.data(withJSONObject: sample),
      let line = String(data: data, encoding: .utf8)
    else { return }
    let toWrite = line + "\n"
    if !FileManager.default.fileExists(atPath: outPath) {
      try? FileManager.default.createDirectory(
        atPath: (outPath as NSString).deletingLastPathComponent,
        withIntermediateDirectories: true
      )
      FileManager.default.createFile(atPath: outPath, contents: nil)
    }
    if let fh = FileHandle(forWritingAtPath: outPath) {
      fh.seekToEndOfFile()
      fh.write(Data(toWrite.utf8))
      try? fh.close()
    }
  }

  // MARK: - Shell helper

  private func runCommandCaptureOut(_ path: String, args: [String]) -> String {
    let p = Process()
    p.launchPath = path
    p.arguments = args
    let pipe = Pipe()
    p.standardOutput = pipe
    p.standardError = FileHandle(forWritingAtPath: "/dev/null")
    do {
      try p.run()
    } catch {
      return ""
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    return String(data: data, encoding: .utf8) ?? ""
  }
}

private final class SensorSamplerMutableBox<T>: @unchecked Sendable {
  var value: T
  init(_ value: T) { self.value = value }
}
