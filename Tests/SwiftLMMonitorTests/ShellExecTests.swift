//
//  ShellExecTests.swift
//  SwiftLMMonitorTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMMonitor

final class ShellExecTests: XCTestCase {
  func testSensorCommandDrainsOutputBeforeWaitingForExit() {
    let output = runCaptureStdout("/usr/bin/printf", arguments: ["%131072s", "x"])
    expect(output.utf8.count) == 131_072
    expect(output.last) == "x"
  }

  func testSensorCommandRejectsPartialOutputOnFailure() {
    // printf writes zero before exiting with an invalid numeric argument.
    let output = runCaptureStdout("/usr/bin/printf", arguments: ["%d", "invalid"])
    expect(output).to(beEmpty())
  }
}
