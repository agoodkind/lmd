//
//  Battery.swift
//  SwiftLMMonitor
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import IOKit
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

  /// Positive watts indicate charging. Negative watts indicate discharging.
  /// The charging flag can lag the instantaneous current.
  public static func signedWatts() -> Double? {
    let service = IOServiceGetMatchingService(
      kIOMainPortDefault, IOServiceMatching("AppleSmartBattery"))
    guard service != IO_OBJECT_NULL else { return nil }
    defer { IOObjectRelease(service) }

    var properties: Unmanaged<CFMutableDictionary>?
    guard IORegistryEntryCreateCFProperties(service, &properties, nil, 0) == KERN_SUCCESS,
      let snapshot = properties?.takeRetainedValue()
    else { return nil }
    return signedWatts(from: snapshot as NSDictionary)
  }

  static func signedWatts(from properties: NSDictionary) -> Double? {
    guard let current = properties["InstantAmperage"] as? NSNumber,
      let voltage = properties["Voltage"] as? NSNumber
    else { return nil }
    // Read the current as a signed value even when the registry uses unsigned storage.
    let microwattsPerWatt = 1_000_000.0
    return Double(current.int64Value) * voltage.doubleValue / microwattsPerWatt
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
