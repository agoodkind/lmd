//
//  SwiftLMCoreTests.swift
//  SwiftLMCoreTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMCore

final class SwiftLMCoreTests: XCTestCase {
  func testAssistantKeepsMTPAndScorerOnlyChangesPrefill() {
    let assistant = ChatLoadOptions(draftModel: "/assistant", speculation: .mtp)
    expect(assistant.speculationDisplayName) == "MTP"
    expect(assistant.draftModelLabel) == "assistant"
    expect(assistant.swiftLMArguments(for: "/target")) == [
      "--mtp", "--mtp-assistant-model", "/assistant",
    ]
    expect(ChatLoadOptions(speculation: .mtp).speculationDisplayName) == "MTP"

    let scorer = ChatLoadOptions(prefillBackend: .specPrefill, draftModel: "/scorer")
    expect(scorer.prefillDisplayName) == "SpecPrefill"
    expect(scorer.speculationDisplayName) == nil
    expect(scorer.draftModelLabel) == "scoring model"
    expect(scorer.swiftLMArguments(for: "/target")) == ["--spec-prefill-draft", "/scorer"]
  }

  func testDraftDisplayDistinguishesStandardAndDFlash() {
    expect(ChatLoadOptions().speculationDisplayName) == nil
    expect(ChatLoadOptions(draftModel: "/draft").speculationDisplayName) == "standard"
    let labels: [(ChatLoadOptions.Speculation, String)] = [
      (.standard, "standard"), (.dflash, "DFlash"), (.dflash2, "DFlash2"),
    ]
    for (mode, label) in labels {
      let options = ChatLoadOptions(draftModel: "/draft", speculation: mode)
      expect(options.speculationDisplayName) == label
      expect(options.draftModelLabel) == "draft"
    }
  }

  func testVersionIsNonEmpty() {
    expect(SwiftLMCore.version.isEmpty) == false
  }
}
