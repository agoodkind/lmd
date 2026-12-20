//
//  BatterySnapshotTests.swift
//  SwiftLMMonitorTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import IOKit.ps
import Nimble
import XCTest

@testable import SwiftLMMonitor

final class BatterySnapshotTests: XCTestCase {
  private func battery(maximum: Int = 50, finishing: Bool = false) -> NSDictionary {
    [
      kIOPSTypeKey: kIOPSInternalBatteryType,
      kIOPSIsPresentKey: true,
      kIOPSCurrentCapacityKey: 41,
      kIOPSMaxCapacityKey: maximum,
      kIOPSIsChargingKey: true,
      kIOPSIsFinishingChargeKey: finishing,
    ]
  }

  func testChargingOnACUsesInternalBatteryCapacity() {
    let ups: NSDictionary = [kIOPSTypeKey: kIOPSUPSType, kIOPSCurrentCapacityKey: 10]
    let snap = Battery.snapshot(source: kIOPMACPowerKey, descriptions: [ups, battery()])
    expect(snap.percent) == 82
    expect(snap.acState) == "charging"
    expect(snap.source) == "AC Power"
  }

  func testBatteryPowerTakesPrecedenceOverChargingFlag() {
    let snap = Battery.snapshot(source: kIOPMBatteryPowerKey, descriptions: [battery()])
    expect(snap.acState) == "battery"
    expect(snap.source) == "Battery Power"
  }

  func testFinishingChargeOnAC() {
    let snap = Battery.snapshot(source: kIOPMACPowerKey, descriptions: [battery(finishing: true)])
    expect(snap.acState) == "ac_not_charging"
  }

  func testACWithoutAnInternalBattery() {
    let snap = Battery.snapshot(source: kIOPMACPowerKey, descriptions: [])
    expect(snap.percent) == 0
    expect(snap.acState) == "ac_not_charging"
    expect(snap.source) == "AC Power"
  }

  func testInvalidCapacityDoesNotDivideByZero() {
    let snap = Battery.snapshot(source: kIOPMBatteryPowerKey, descriptions: [battery(maximum: 0)])
    expect(snap.percent) == 0
  }

  func testSignedWattsUsesInstantaneousCurrentAndPackVoltage() {
    let properties: NSDictionary = [
      "InstantAmperage": 1_500, "Voltage": 12_500, "Amperage": 0, "CellVoltage": 4_200,
    ]
    expect(Battery.signedWatts(from: properties)) == 18.75
  }

  func testSignedWattsPreservesNegativeCurrentInUnsignedStorage() {
    let current = UInt64(bitPattern: -500)
    let properties: NSDictionary = ["InstantAmperage": current, "Voltage": 12_000]
    expect(Battery.signedWatts(from: properties)) == -6
  }

  func testSignedWattsDistinguishesIdleFromMissingReadings() {
    expect(Battery.signedWatts(from: ["InstantAmperage": 0, "Voltage": 12_000])) == 0
    expect(Battery.signedWatts(from: ["Voltage": 12_000])) == nil
    expect(Battery.signedWatts(from: ["InstantAmperage": 500])) == nil
  }

  func testActiveEnergyMode() {
    expect(Battery.isHighPowerMode(["LowPowerMode": 2, "HighPowerMode": 0])) == true
    expect(Battery.isHighPowerMode(["LowPowerMode": 1])) == false
    expect(Battery.isHighPowerMode(["LowPowerMode": 0])) == false
    expect(Battery.isHighPowerMode([:])) == false
  }
}
