//
//  LibraryTabTests.swift
//  SwiftLMTUITests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMTUI

final class LibraryTabTests: XCTestCase {
  private func fixtureEntries() -> [LibraryEntry] {
    [
      LibraryEntry(
        id: "a", displayName: "Alpha", slug: "test/alpha",
        sizeGB: 5, isLoaded: true, inFlightRequests: 0
      ),
      LibraryEntry(
        id: "b", displayName: "Beta", slug: "test/beta",
        sizeGB: 10, isLoaded: false, inFlightRequests: 0
      ),
      LibraryEntry(
        id: "c", displayName: "Gamma", slug: "test/gamma",
        sizeGB: 20, isLoaded: true, inFlightRequests: 2
      ),
    ]
  }

  func testJKNavigates() {
    let tab = LibraryTab()
    tab.entries = fixtureEntries()
    expect(tab.selection) == 0
    _ = tab.handle(.key(.scrollDown))
    expect(tab.selection) == 1
    _ = tab.handle(.key(.scrollDown))
    expect(tab.selection) == 2
    _ = tab.handle(.key(.scrollDown))  // clamp at last
    expect(tab.selection) == 2
    _ = tab.handle(.key(.scrollUp))
    expect(tab.selection) == 1
  }

  func testLoadCharProducesCommand() {
    let tab = LibraryTab()
    tab.entries = fixtureEntries()
    _ = tab.handle(.key(.scrollDown))  // selection now 1 = Beta
    let action = tab.handleChar("l")
    if case .command(let name, let payload) = action {
      expect(name) == "preload"
      expect(payload["model"]) == "b"
    } else {
      fail("expected preload command, got \(action)")
    }
  }

  func testUnloadCharProducesCommand() {
    let tab = LibraryTab()
    tab.entries = fixtureEntries()
    let action = tab.handleChar("u")
    if case .command(let name, _) = action {
      expect(name) == "unload"
    } else {
      fail("expected unload, got \(action)")
    }
  }

  func testRenderIncludesLoadedAndIdleMarkers() {
    let tab = LibraryTab()
    tab.entries = fixtureEntries()
    let buf = BufferedScreen(rows: 30, cols: 160)
    tab.render(into: buf, contentRows: 1...25)
    let combined = buf.rowsPainted.values.joined(separator: "\n")
    expect(combined.contains("loaded")) == true
    expect(combined.contains("idle")) == true
    expect(combined.contains("busy")) == true
    expect(combined.contains("Alpha")) == true
    expect(combined.contains("Beta")) == true
    expect(combined.contains("Gamma")) == true
  }

  func testEmptyEntriesShowsMessage() {
    let tab = LibraryTab()
    let buf = BufferedScreen(rows: 10, cols: 80)
    tab.render(into: buf, contentRows: 1...8)
    let combined = buf.rowsPainted.values.joined(separator: "\n")
    expect(combined.contains("no models found")) == true
  }

  func testPrefillDetailsShowScoringModelWithoutSpeculation() {
    var settings = LibraryEntry.ChatDetails()
    settings.prefillBackend = "SpecPrefill"
    settings.draftModel = "Tiny scorer"
    settings.draftLabel = "scoring model"
    let rows = settings.lines(width: 80).joined(separator: "\n")
    expect(rows).to(contain("scoring model"))
    expect(rows).to(contain("Tiny scorer"))
    expect(rows).toNot(contain("draft"))
    expect(rows).toNot(contain("speculation"))
  }

  func testSelectedLoadedChatDetailsTrackRefreshAndSelection() {
    let tab = LibraryTab()
    var entries = fixtureEntries()
    var settings = LibraryEntry.ChatDetails(estimatedBytes: 12_345, isLowerBound: true)
    settings.activeBytes = 4_096
    settings.cacheBytes = 128
    settings.loadPeakBytes = 6_144
    settings.peakBytes = 8_192
    settings.parallel = 2
    settings.prefillSize = 256
    settings.contextLength = 8_192
    settings.promptCacheDiskMB = 4_096
    settings.promptCacheEntries = 3
    settings.memoryLimitMB = 16_384
    settings.kvBits = 16
    settings.speculation = "DFlash2"
    settings.draftModel = "Tiny draft"
    entries[0].chat = settings
    tab.entries = entries

    func rendered() -> String {
      let screen = BufferedScreen(rows: 30, cols: 120)
      tab.render(into: screen, contentRows: 1...25)
      return screen.rowsPainted.values.joined(separator: "\n")
    }
    let initial = rendered()
    for value in [
      "lower bound", "12345 bytes", "4096 MiB", "3 entries", "16 bits",
      "4096 bytes", "128 bytes", "6144 bytes", "8192 bytes", "MLX peak",
      "256 tokens", "8192 tokens", "16384 MiB", "DFlash2", "Tiny draft",
    ] {
      expect(initial.contains(value)) == true
    }
    entries[0].chat?.peakBytes = 9_000
    entries[0].chat?.isLowerBound = false
    entries[0].chat?.promptCacheDiskMB = 0
    tab.entries = entries
    let refreshed = rendered()
    expect(refreshed.contains("9000 bytes")) == true
    expect(refreshed.contains("estimate")) == true
    expect(refreshed.contains("lower bound")) == false
    expect(refreshed.contains("off")) == true
    _ = tab.handle(.key(.scrollDown))
    let other = rendered()
    expect(other.contains("disk quota")) == false
    expect(other.contains("12345 bytes")) == false
  }
}
