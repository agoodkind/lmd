//
//  CapturedStdoutTests.swift
//  LMDDevTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd_dev

final class CapturedStdoutTests: XCTestCase {
  func testRunCapturedStdoutIgnoresStderrWarnings() throws {
    let tool = try DevTool()
    let expectedPath = "/tmp/example/.build/arm64-apple-macosx/release"
    let result = try tool.runCapturedStdout(
      "/bin/sh",
      [
        "-c",
        "printf 'warning: deprecation on stderr\\n' >&2; printf '%s\\n' '\(expectedPath)'",
      ])
    expect(result.status) == 0
    expect(result.output.trimmingCharacters(in: .whitespacesAndNewlines)) == expectedPath
  }
}
