//
//  Qwen4BatchTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-26.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

@testable import SwiftLM

final class Qwen4BatchTests: XCTestCase {
  private static let limit = 12
  private let parameters = GenerateParameters(maxTokens: limit, temperature: 0)
  private let question = (0..<40).map { 8 + $0 * 13 % 50 }

  func testTextRequestsShareTheModelWithoutChangingReplies() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let container = try await Qwen4Fixture.container()
      let supported = await ContinuousBatcher.supports(container)
      expect(supported) == true
      let store = PromptCache(maxEntries: 2)
      let steps = AsyncStream<Int>.makeStream()
      let resume = AsyncStream<Void>.makeStream()
      let pause: @Sendable (Int) async -> Void = { count in
        steps.continuation.yield(count)
        for await _ in resume.stream { break }
      }
      let batcher = ContinuousBatcher(
        container: container, promptCache: store, prefillSize: 8, afterStep: pause)
      let first = [7] + question + [7, 5]
      let second = [7] + question.reversed() + [9, 7, 5]

      // The second request joins while the first one is still running.
      var sizes = steps.stream.makeAsyncIterator()
      let early = try await submit(first, to: batcher, store: store)
      let alone = await sizes.next()
      expect(alone) == 1
      let late = try await submit(second, to: batcher, store: store)
      resume.continuation.yield(())
      let joined = await sizes.next()
      expect(joined) == 2
      resume.continuation.finish()
      let replies = try await (reply(early), reply(late))
      let expected = try await (reference(first, container), reference(second, container))
      expect(replies.0) == expected.0
      expect(replies.1) == expected.1
      expect(expected.0) != expected.1

      let followUp = first + [6, 8, 7] + question.reversed() + [7, 5]
      let resumed = try await reply(submit(followUp, to: batcher, store: store))
      let control = try await reference(followUp, container)
      expect(resumed) == control
    }
  }

  func testMediaRequestsUseTheOrdinaryPath() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let store = PromptCache()
      let batcher = ContinuousBatcher(
        container: try await Qwen4Fixture.container(), promptCache: store, prefillSize: 8)
      let image = LMInput.ProcessedImage(
        pixels: .ones([4, 24], type: Float.self), frames: [THW(1, 2, 2)])
      let stream = try await submit([7, 62, 60, 63, 7, 5], to: batcher, store: store, image: image)
      expect(stream == nil) == true
    }
  }

  private func submit(
    _ tokens: [Int],
    to batcher: ContinuousBatcher,
    store: PromptCache,
    image: LMInput.ProcessedImage? = nil
  ) async throws -> AsyncStream<Generation>? {
    let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
    return try await batcher.generate(
      tokens: tokens,
      input: LMInput(text: .init(tokens: ids), image: image),
      limit: Self.limit,
      parameters: parameters,
      slot: GenerationSlot(semaphore: AsyncSemaphore(limit: 1)),
      scope: await store.scope(for: nil))
  }

  private func reply(_ stream: AsyncStream<Generation>?) async throws -> String {
    var output = ""
    for await event in try XCTUnwrap(stream) { output += event.chunk ?? "" }
    return output
  }

  private func reference(_ tokens: [Int], _ container: ModelContainer) async throws -> String {
    try await container.perform { [parameters] context in
      var iterator = try TokenIterator(
        input: LMInput(tokens: MLXArray(tokens.map(Int32.init))),
        model: context.model,
        parameters: parameters)
      return context.tokenizer.decode(tokenIds: Array(AnyIterator { iterator.next() }))
    }
  }
}
