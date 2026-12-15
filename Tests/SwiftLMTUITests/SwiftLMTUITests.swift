//
//  SwiftLMTUITests.swift
//  SwiftLMTUITests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Nimble
import XCTest

@testable import SwiftLMTUI

final class SwiftLMTUITests: XCTestCase {
  func testTerminalSizeTracksResizes() throws {
    let fallback = (rows: 41, cols: 103)
    var controller: Int32 = -1
    var terminal: Int32 = -1
    var window = winsize(ws_row: 27, ws_col: 91, ws_xpixel: 0, ws_ypixel: 0)
    guard openpty(&controller, &terminal, nil, nil, &window) == 0 else {
      throw XCTSkip("Cannot allocate a pseudo-terminal.")
    }
    defer {
      close(controller)
      close(terminal)
    }
    let original = Screen.currentSize(fileDescriptor: terminal, fallback: fallback)
    expect(original.rows) == 27
    expect(original.cols) == 91

    window.ws_row = 35
    window.ws_col = 128
    let result = ioctl(terminal, UInt(TIOCSWINSZ), &window)
    expect(result) == 0
    let resized = Screen.currentSize(fileDescriptor: terminal, fallback: fallback)
    expect(resized.rows) == 35
    expect(resized.cols) == 128

    window.ws_row = 0
    let reset = ioctl(terminal, UInt(TIOCSWINSZ), &window)
    expect(reset) == 0
    let empty = Screen.currentSize(fileDescriptor: terminal, fallback: fallback)
    expect(empty.rows) == fallback.rows
    expect(empty.cols) == fallback.cols
  }

  func testMissingTerminalUsesTheRequestedFallback() {
    let fallback = (rows: 41, cols: 103)
    let missing = Screen.currentSize(fileDescriptor: -1, fallback: fallback)
    expect(missing.rows) == fallback.rows
    expect(missing.cols) == fallback.cols
  }

  func testVersionIsNonEmpty() {
    expect(SwiftLMTUI.version.isEmpty) == false
  }
}
