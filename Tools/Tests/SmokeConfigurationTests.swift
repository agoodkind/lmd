//
//  SmokeConfigurationTests.swift
//  LMDDevTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd_dev

final class SmokeConfigurationTests: XCTestCase {
  func testUsesTheSelectedBuildUnlessTheCallerSuppliesABinaryDirectory() throws {
    let root = URL(fileURLWithPath: "/checkout", isDirectory: true)
    let environment = ["LMD_PORT": "15604"]
    for build in ["Debug", "Release"] {
      let config = try SmokeConfiguration(environment: environment, repoRoot: root, build: build)
      expect(config.binaryDirectory.path) == "/checkout/Products/Build/\(build)"
    }

    let custom = try SmokeConfiguration(
      environment: ["LMD_BINARY_DIR": "/staged", "LMD_SMOKE_USE_RUNNING_DAEMON": "1"],
      repoRoot: root,
      build: "Debug")
    expect(custom.binaryDirectory.path) == "/staged"
    expect(custom.useRunningDaemon) == true
  }
}
