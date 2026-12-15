//
//  Battery.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import IOKit.ps
import SystemConfiguration

private let log = AppLogger.logger(category: "BatterySensor")

// MARK: - Battery

/// Battery and power-adapter state from the current IOKit power source snapshot.
public struct BatterySnapshot: Sendable, Equatable {
  /// Charge percentage in 0...100.
  public let percent: Int
  /// `"charging"`, `"ac_not_charging"`, `"battery"`, or `"unknown"`.
  public let acState: String
  /// Reported power source name (e.g. `"AC Power"`, `"Battery Power"`).
  public let source: String
}

public enum Battery {
  public static func read() -> BatterySnapshot {
    guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
      let source = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() as String?,
      let sources = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef]
    else {
      log.error("battery.power_sources_unavailable")
      return BatterySnapshot(percent: 0, acState: "unknown", source: "unknown")
    }
    let descriptions = sources.compactMap { item in
      IOPSGetPowerSourceDescription(info, item)?.takeUnretainedValue() as NSDictionary?
    }
    return snapshot(source: source, descriptions: descriptions)
  }

  static func snapshot(source: String, descriptions: [NSDictionary]) -> BatterySnapshot {
    let battery = descriptions.first { item in
      item[kIOPSTypeKey] as? String == kIOPSInternalBatteryType
        && item[kIOPSIsPresentKey] as? Bool != false
    }
    let onAC = source == kIOPMACPowerKey
    let charging = battery?[kIOPSIsChargingKey] as? Bool == true
    let finishing = battery?[kIOPSIsFinishingChargeKey] as? Bool == true
    var state = "battery"
    if onAC {
      state = charging && !finishing ? "charging" : "ac_not_charging"
    }
    return BatterySnapshot(percent: percent(battery), acState: state, source: source)
  }

  private static func percent(_ battery: NSDictionary?) -> Int {
    guard let current = battery?[kIOPSCurrentCapacityKey] as? Int,
      let maximum = battery?[kIOPSMaxCapacityKey] as? Int, maximum > 0
    else { return 0 }
    let fullCharge = 100
    return min(max(current, 0), maximum) * fullCharge / maximum
  }

  /// Authoritative signed battery power in watts.
  ///
  /// Positive = energy entering the battery (charging).
  /// Negative = energy leaving the battery (discharging).
  /// `nil` if ioreg didn't expose the required fields.
  ///
  /// Sourced from AppleSmartBattery.InstantAmperage × Voltage. This is
  /// the only reading we trust for direction. The charging flag can lag
  /// instantaneous current and SMC's PPBR sign convention varies.
  public static func signedWatts() -> Double? {
    parseSignedWatts(runCaptureStdout("/usr/sbin/ioreg", arguments: ["-rn", "AppleSmartBattery"]))
  }

  /// Parse ioreg AppleSmartBattery output for signed battery power.
  /// Exposed for tests.
  public static func parseSignedWatts(_ text: String) -> Double? {
    var amperageMilliAmps: Int64?
    var voltageMilliVolts: Int64?
    for raw in text.split(separator: "\n") {
      let line = String(raw)
      if line.contains("\"InstantAmperage\""),
        let r = line.range(of: #"=\s*(\d+)"#, options: .regularExpression)
      {
        let s = String(line[r])
          .replacingOccurrences(of: "=", with: "")
          .trimmingCharacters(in: .whitespaces)
        if let n = UInt64(s) {
          amperageMilliAmps = Int64(bitPattern: n)
        }
      }
      if line.contains("\"Voltage\""),
        !line.contains("Pack"),
        !line.contains("Cell"),
        let r = line.range(of: #"=\s*(\d+)"#, options: .regularExpression)
      {
        let s = String(line[r])
          .replacingOccurrences(of: "=", with: "")
          .trimmingCharacters(in: .whitespaces)
        voltageMilliVolts = Int64(s)
      }
    }
    guard let mA = amperageMilliAmps, let mV = voltageMilliVolts else { return nil }
    return (Double(mA) * Double(mV)) / 1_000_000
  }

  /// Read the active energy mode for the current power source.
  public static func highPowerModeActive() -> Bool {
    let key = "State:/IOKit/PowerManagement/CurrentSettings" as CFString
    guard let settings = SCDynamicStoreCopyValue(nil, key) as? NSDictionary else {
      log.error("battery.power_settings_unavailable")
      return false
    }
    return isHighPowerMode(settings)
  }

  static func isHighPowerMode(_ settings: NSDictionary) -> Bool {
    // macOS stores the active energy mode under the historical LowPowerMode key.
    let highPowerMode = 2
    return settings["LowPowerMode"] as? Int == highPowerMode
  }
}
