//
//  DFlashLoadTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class DFlashLoadTests: XCTestCase {
  private let model = ModelDescriptor(
    id: "target", displayName: "target", path: "/target.gguf", sizeBytes: 532_517_120)

  private func resolve(_ options: ChatLoadOptions, path: String = "/local/math") throws
    -> ModelLoadConfig
  {
    let draft = ModelDescriptor(id: "math", displayName: "math", path: path, sizeBytes: 173_050_824)
    return try ModelLoadRequest(model: model.id, chat: options).resolvedConfig(
      for: model,
      maxParallel: 2,
      resolve: { $0 == draft.id ? draft : nil },
      sameTokenizer: { _, _ in
        fail("DFlash uses the target tokenizer.")
        return false
      })
  }

  func testDFlashResolvesExplicitLocalDraftAndPreservesTheDFlash2Override() throws {
    let data = Data(#"{"draft_model":"math","speculation":"dflash"}"#.utf8)
    let options = try JSONDecoder().decode(ChatLoadOptions.self, from: data)
    let config = try resolve(options)
    expect(config.draftBytes) == 173_050_824
    expect(config.chat?.requiresMemoryEstimate) == true
    expect(config.chat?.swiftLMArguments(for: self.model.path)) == [
      "--dflash", "--draft-model", "/local/math",
    ]
    let override = try resolve(.init(draftModel: "math", speculation: .dflash2))
    expect(override.chat?.speculation) == .dflash2
    expect(override.chat?.draftModel) == "/local/math"
  }

  func testDFlashRequiresASafetensorsDraftAndCompatibleExecutionOptions() {
    for settings in [
      ChatLoadOptions(speculation: .dflash),
      .init(draftModel: "math", speculation: .dflash, preemption: true),
      .init(draftModel: "math", speculation: .dflash, promptCacheEntries: 1),
      .init(draftModel: "math", speculation: .dflash, promptCacheDiskMB: 1),
    ] {
      expect(try self.resolve(settings)).to(throwError())
    }
    let options = ChatLoadOptions(draftModel: "math", speculation: .dflash)
    expect(try self.resolve(options, path: "/math.gguf")).to(throwError())
  }
}
