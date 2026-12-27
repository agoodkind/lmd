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
import MLXInferenceCore
import MLXLLM
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest
import os

@testable import SwiftLM

final class Qwen4BatchTests: XCTestCase {
  private static let limit = 12
  private static let penalty: Float = 0.5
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
        container: container,
        promptCache: store,
        prefillSize: 8,
        separateRows: true,
        afterStep: pause)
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

  func testToolAndReasoningRequestsJoinTheBatchWithTheSameEvents() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let container = try await Qwen4Fixture.container(writesToolCalls: true)
      let ordinary = try await session(container, batched: false)
      let batched = try await session(container, batched: true)
      let expected = try await events(start(.tools, in: ordinary))
      let joined = try await events(start(.tools, in: batched))
      expect(joined) == expected
      expect(joined.contains { $0.hasPrefix("tools: read") }) == true
      let peak = await batched.batcher?.peakBatchSize
      expect(peak) == 1
    }
  }

  func testOverlappingRequestTypesMatchSeparateRuns() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let container = try await Qwen4Fixture.container()
      let kinds = Kind.allCases
      var expected = [[String]]()
      for kind in kinds {
        let alone = try await session(container, batched: false)
        expected.append(try await events(start(kind, in: alone)))
      }
      let shared = try await session(container, batched: true)
      var streams = [AsyncStream<Generation>]()
      for kind in kinds + kinds { streams.append(try await start(kind, in: shared)) }
      for (index, stream) in streams.enumerated() {
        let reply = await events(stream)
        expect(reply).to(equal(expected[index % kinds.count]), description: "request \(index)")
      }
    }
  }

  func testCancelledReplyReleasesTheModel() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let container = try await Qwen4Fixture.container()
      let shared = try await session(container, batched: true)
      do {
        let stream = try await start(.penalty, in: shared)
        for await _ in stream { break }
      }
      let next = try await events(start(.text, in: shared))
      expect(next.isEmpty) == false
    }
  }

  func testTurnBlocksOtherModelWorkUntilItsRelease() async throws {
    await LMDModelTypes.register()
    let container = try await Qwen4Fixture.container()
    let created = await container.perform { ModelTurn(container, model: $0.model) }
    let turn = try XCTUnwrap(created)
    let order = OSAllocatedUnfairLock(initialState: [String]())
    await turn.beforeNextToken()()
    let other = Task {
      await container.perform { _ in order.withLock { $0.append("other") } }
    }
    order.withLock { $0.append("token") }
    turn.release()
    await other.value
    expect(order.withLock { $0 }) == ["token", "other"]
  }

  private enum Kind: CaseIterable {
    case text, tools, image, penalty
  }

  private func session(_ container: ModelContainer, batched: Bool) async throws
    -> CompletionSession
  {
    let server = try MLXServer.parse(["--model", "fixture/qwen4"])
    let store = PromptCache(maxEntries: 2)
    return CompletionSession(
      config: await server.serverConfig(loadedAsVision: true, mtpDrafter: nil),
      container: container,
      promptCache: store,
      batcher: batched
        ? ContinuousBatcher(
          container: container, promptCache: store, prefillSize: 8, separateRows: true) : nil,
      speculativeBatcher: nil,
      coreMLPrefill: nil,
      draft: nil,
      numDraftTokens: 0)
  }

  private func start(_ kind: Kind, in session: CompletionSession) async throws
    -> AsyncStream<Generation>
  {
    let tokens = [7] + question + (kind == .image ? [62, 60, 63] : []) + [7, 5]
    let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
    let image = LMInput.ProcessedImage(
      pixels: .ones([4, 24], type: Float.self), frames: [THW(1, 2, 2)])
    var settings = parameters
    if kind == .penalty { settings.frequencyPenalty = Self.penalty }
    var request = session.generation(
      LMInput(text: .init(tokens: ids), image: kind == .image ? image : nil),
      tokens: tokens,
      parameters: settings,
      scope: await session.promptCache.scope(for: nil),
      slot: GenerationSlot(semaphore: AsyncSemaphore(limit: 1)))
    if kind == .tools {
      request.toolSpecs = [["type": "function", "function": ["name": "read"]]]
      request.enableThinking = true
      request.thinkingPreOpened = true
    }
    return try await session.start(request, limit: Self.limit, allowBatching: kind == .text).0
  }

  private func events(_ stream: AsyncStream<Generation>) async -> [String] {
    var kinds = [String: String]()
    for await event in stream {
      if let text = event.chunk { kinds["text", default: ""] += text }
      if case .reasoning(let text) = event { kinds["reasoning", default: ""] += text }
      if let call = event.toolCall { kinds["tools", default: ""] += call.function.name }
      if let info = event.info { kinds["count"] = "\(info.generationTokenCount)" }
    }
    return kinds.map { "\($0.key): \($0.value)" }.sorted()
  }

  private func submit(
    _ tokens: [Int],
    to batcher: ContinuousBatcher,
    store: PromptCache
  ) async throws -> AsyncStream<Generation>? {
    let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
    return try await batcher.generate(
      tokens: tokens,
      input: LMInput(text: .init(tokens: ids)),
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

// MARK: - Qwen4BatchTests

extension Qwen4BatchTests {
  private func loadedSession(_ directory: URL, streaming: Bool) async throws -> CompletionSession {
    let arguments = ["--model", directory.path, "--parallel", "2", "--prompt-cache-entries", "2"]
    let server = try MLXServer.parse(streaming ? arguments + ["--stream-experts"] : arguments)
    let configuration = ModelConfiguration(directory: directory)
    let architecture = try await ModelArchitectureProbe.inspect(configuration: configuration)
    let vision = try server.checkpointVision(for: architecture, gguf: false)
    expect(vision) == true
    let tokenizer = Qwen4Fixture.TurnTokens(writesToolCalls: false)
    let resolved = configuration.resolved(modelDirectory: directory, tokenizerDirectory: directory)
    let context =
      if streaming {
        try await Qwen4MoEVisionModel.loadStreaming(configuration: resolved, using: tokenizer)
      } else {
        try await VLMModelFactory.shared._load(configuration: resolved, tokenizerLoader: tokenizer)
      }
    let container = ModelContainer(context: context)
    let experts = try await server.checkedExperts(in: container, gguf: nil)
    let config = await server.serverConfig(
      loadedAsVision: vision, mtpDrafter: nil, experts: experts, target: container)
    let store = PromptCache(maxEntries: 2)
    let batchVision = try await server.supportsVisionBatching(container, loadedAsVision: vision)
    let batcher = await server.makeContinuousBatcher(
      container: container,
      promptCache: store,
      config: config,
      batchVision: batchVision,
      audioEnabled: false)
    return CompletionSession(
      config: config,
      container: container,
      promptCache: store,
      batcher: batcher,
      speculativeBatcher: nil,
      coreMLPrefill: nil,
      draft: nil,
      numDraftTokens: 0)
  }

  private func checkpoint() async throws -> URL {
    await LMDModelTypes.register()
    let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try await Qwen4Fixture.writeCheckpoint(to: directory)
    return directory
  }

  func testStreamedVisionReportsTruncatedExpertsBeforeAnswering() async throws {
    try await Device.withDefaultDevice(.cpu) {
      let directory = try await checkpoint()
      let streamed = try await loadedSession(directory, streaming: true)
      let file = directory.appending(component: Qwen4Fixture.expertShard)
      let shard = try FileHandle(forWritingTo: file)
      try shard.truncate(atOffset: 0)
      try shard.close()
      do {
        try await streamed.container.perform { context in
          let image = LMInput.ProcessedImage(
            pixels: .ones([4, 24], type: Float.self), frames: [THW(1, 2, 2)])
          let input = LMInput(text: .init(tokens: MLXArray([1, 62, 60, 63, 2])), image: image)
          _ = try context.model.prepare(
            input,
            cache: context.model.newCache(parameters: nil),
            state: nil,
            prefill: PrefillParameters())
        }
        XCTFail("Qwen4 accepted an incomplete expert weight.")
      } catch {
        guard case Qwen4ExpertError.truncated(let name) = error else { throw error }
        expect(name).to(contain(".mlp.switch_mlp."))
      }
    }
  }

  func testStreamedVisionMatchesResidentImageAndTextReplies() async throws {
    try await Device.withDefaultDevice(.cpu) {
      let directory = try await checkpoint()
      let resident = try await loadedSession(directory, streaming: false)
      let referenceImage = try await events(start(.image, in: resident))
      let referenceText = try await events(start(.text, in: resident))
      expect(referenceImage.contains { $0.hasPrefix("text: ") }) == true
      expect(referenceText.contains { $0.hasPrefix("text: ") }) == true

      let streamed = try await loadedSession(directory, streaming: true)
      let storage = try XCTUnwrap(streamed.config.experts)
      expect(storage.metrics().readCount) == 0
      let image = try await start(.image, in: streamed)
      let text = try await start(.text, in: streamed)
      let actualImage = await events(image)
      let actualText = await events(text)
      try storage.throwIfFailed()
      expect(storage.metrics().bytesRead) > 0
      expect(actualImage) == referenceImage
      expect(actualText) == referenceText
      let peak = await streamed.batcher?.peakBatchSize
      expect(peak) == 1
    }
  }
}
