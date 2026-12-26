//
//  PromptReuseTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon
import Nimble
import XCTest

@testable import SwiftLM

final class PromptReuseTests: XCTestCase {
  func testRepeatedChatReusesThePromptInBufferedAndStreamingReplies() async throws {
    let directory = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("Fixtures/inference/dense")
    let container = try await LLMModelFactory.shared.loadContainer(
      from: directory, using: TransformersTokenizerLoader())
    let server = try MLXServer.parse(["--model", directory.path, "--no-token-echo"])
    let config = await server.serverConfig(
      loadedAsVision: false, mtpDrafter: nil, target: container)
    for streaming in [false, true] {
      let cache = PromptCache()
      let body = """
        {"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0,
         "ignore_eos":true,"stream":\(streaming),"stream_options":{"include_usage":true}}
        """
      func send() async throws -> (text: String, usage: ServerReply.Usage) {
        let replies = try await ServerReply.chat(
          body, container: container, config: config, promptCache: cache)
        let output = replies.flatMap(\.choices).compactMap { $0.message ?? $0.delta }
        let usage = try XCTUnwrap(replies.compactMap(\.usage).last)
        return (output.compactMap(\.content).joined(), usage)
      }
      let cold = try await send()
      let warm = try await send()
      expect(cold.text).toNot(beEmpty())
      expect(warm.text) == cold.text
      expect(cold.usage.details.cachedTokens) == 0
      expect(warm.usage.promptTokens) == cold.usage.promptTokens
      expect(warm.usage.details.cachedTokens) == warm.usage.promptTokens - 1
    }
  }
}
