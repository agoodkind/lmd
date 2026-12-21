//
//  MLXVLMVideoBackendTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-09.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Nimble
import SwiftLMCore
import Synchronization
import XCTest

@testable import SwiftLMBackend

final class MLXVLMVideoBackendTests: XCTestCase {
  func testQwen4CompatibilityTokenizerRendersToolCallsAndPriorReasoning() async throws {
    #if SWIFT_PACKAGE
      let bundle = Bundle.module
    #else
      let bundle = Bundle(for: MLXVLMVideoBackendTests.self)
    #endif
    let fixture = try XCTUnwrap(bundle.url(forResource: "GemmaVideoTokenizer", withExtension: nil))
    let manager = FileManager.default
    let root = manager.temporaryDirectory.appending(component: UUID().uuidString)
    try manager.createDirectory(at: root, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    let compatibility = root.appending(path: "tokenizer-compat", directoryHint: .isDirectory)
    try manager.copyItem(at: fixture, to: compatibility)
    try manager.copyItem(
      at: fixture.appending(path: "Qwen4.jinja"),
      to: compatibility.appending(path: "chat_template.jinja"))

    let loader = VideoTokenizerLoader()
    let tokenizer = try await loader.load(from: root)
    let assistant: MLXLMCommon.Message = [
      "role": "assistant", "content": "<think>\n2\n</think>\n3", "tool_calls": [["id": "1"]],
    ]
    let ids = try tokenizer.applyChatTemplate(
      messages: [assistant], tools: nil, additionalContext: ["suffix": "4"])
    expect(ids) == tokenizer.encode(text: "1234", addSpecialTokens: false)
    expect(tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)) == "1234"

    for name in ["tokenizer.json", "tokenizer_config.json"] {
      try manager.copyItem(at: fixture.appending(path: name), to: root.appending(path: name))
    }
    let ordinary = try await loader.load(from: root)
    let prompt = try ordinary.applyChatTemplate(messages: [["role": "user", "content": "Describe"]])
    expect(prompt) == ordinary.encode(text: "Describe", addSpecialTokens: false)
  }

  func testOverlappingVideoRequestsShareOneLoadAndCanRetryAfterFailure() async throws {
    actor Attempts {
      var count = 0

      func load(_ url: URL) throws -> ModelContainer {
        count += 1
        throw MLXVLMVideoBackendError.modelNotLoaded(modelID: url.lastPathComponent)
      }
    }
    let attempts = Attempts()
    let model = try MLXVLMVideoModelDescriptor(id: "tiny", displayName: "Tiny", path: "/tiny")
    let backend = MLXVLMVideoBackend(model: model)
    func beginPair(_ host: isolated MLXVLMVideoBackend) throws -> [Task<Void, Error>] {
      try (0..<2).map { _ in
        try XCTUnwrap(host.loadTask { url in try await attempts.load(url) })
      }
    }
    for expected in 1...2 {
      for task in try await beginPair(backend) {
        let result = await task.result
        expect { try result.get() }.to(
          throwError(MLXVLMVideoBackendError.modelNotLoaded(modelID: "tiny")))
      }
      let count = await attempts.count
      expect(count) == expected
    }
  }

  func testModelDescriptorUsesConcreteModelDescriptorPath() throws {
    let descriptor = ModelDescriptor(
      id: "local-vlm",
      displayName: "Local VLM",
      path: "/tmp/local-vlm",
      sizeBytes: 42,
      kind: .chat
    )

    let videoDescriptor = try MLXVLMVideoModelDescriptor(descriptor: descriptor)

    expect(videoDescriptor.id) == "local-vlm"
    expect(videoDescriptor.displayName) == "Local VLM"
    expect(videoDescriptor.path) == "/tmp/local-vlm"
    expect(videoDescriptor.directoryURL.path) == "/tmp/local-vlm"
    expect(videoDescriptor.sizeBytes) == 42
    expect(videoDescriptor.directoryURL.hasDirectoryPath) == true
  }

  func testGGUFVideoLoadsTheFileInsteadOfADirectory() throws {
    let descriptor = try MLXVLMVideoModelDescriptor(
      id: "qwen", displayName: "Qwen", path: "/tmp/qwen.GGUF")
    expect(descriptor.directoryURL.hasDirectoryPath) == false
    expect(descriptor.directoryURL.pathExtension) == "GGUF"
  }

  func testRequestPreservesVideoSamplingHintsButMarksBackendAsAuthoritative() throws {
    let videoURL = try makeTemporaryVideoFile()
    let request = MLXVLMVideoCompletionRequest(
      chatText: "Describe the clip.",
      videoURLs: [videoURL],
      fps: 2,
      maxFrames: 12,
      maxTokens: 64,
      temperature: 0
    )

    expect { try request.validate() }.toNot(throwError())
    let metadata = MLXVLMVideoMetadata(request: request)

    expect(metadata.videoCount) == 1
    expect(metadata.requestedFPS) == 2
    expect(metadata.requestedMaxFrames) == 12
    expect(metadata.sampledFPS) == nil
    expect(metadata.sampledFrameCount) == nil
  }

  func testReplacingVideosPreservesRequestedAndSampledMetadata() throws {
    let videoURL = try makeTemporaryVideoFile()
    let request = MLXVLMVideoCompletionRequest(
      chatText: "Describe the clip.",
      videoURLs: [videoURL],
      fps: 16,
      maxFrames: 48,
      maxTokens: 64,
      temperature: 0,
      ignoreEOS: true,
      returnProgress: true,
      stopSequences: ["END", "finish"]
    )
    let replaced = request.replacingVideos([.frames([])], sampledFrameCount: 32, sampledFPS: 16)
    let metadata = MLXVLMVideoMetadata(request: replaced)

    expect(replaced.ignoreEOS) == true
    expect(replaced.returnProgress) == true
    expect(replaced.stopSequences) == ["END", "finish"]
    expect(metadata.videoCount) == 1
    expect(metadata.requestedFPS) == 16
    expect(metadata.requestedMaxFrames) == 48
    expect(metadata.sampledFPS) == 16
    expect(metadata.sampledFrameCount) == 32
  }

}

// MARK: - MLXVLMVideoBackendTests

extension MLXVLMVideoBackendTests {
  func testVideoStopCountsRawTokensAcrossBufferedUTF8Bytes() async throws {
    let model = try MLXVLMVideoModelDescriptor(id: "tiny", displayName: "Tiny", path: "/tiny")
    let backend = MLXVLMVideoBackend(model: model)
    let pending = await backend.loadTask { _ in
      let tokenizer = BytePrompt()
      return ModelContainer(
        context: ModelContext(
          configuration: .init(id: "tiny"),
          model: NextByte(),
          processor: tokenizer,
          tokenizer: tokenizer))
    }
    let load = try XCTUnwrap(pending)
    try await load.value
    let request = MLXVLMVideoCompletionRequest(
      chatText: "Q",
      videoURLs: [try makeTemporaryVideoFile()],
      maxTokens: 6,
      temperature: 0,
      stopSequences: ["猫!"])

    // The detokenizer needs three IDs for 猫. The stop matcher withholds both 猫 and !.
    var chunks: [String] = []
    var completion: MLXVLMVideoCompletionInfo?
    for try await event in try await backend.stream(request) {
      switch event {
      case .chunk(let text): chunks.append(text)
      case .info(let info): completion = info
      case .progress: fail("Unexpected progress report.")
      }
    }
    expect(chunks) == ["A"]
    expect(completion?.stopSequence) == "猫!"
    expect(completion?.generationTokenCount) == 5
    let buffered = try await backend.complete(request)
    await backend.shutdown()
    expect(buffered.choices.first?.message.content) == "A"
    expect(buffered.choices.first?.stopSequence) == "猫!"
    expect(buffered.usage?.completionTokens) == 5
    expect(buffered.usage?.totalTokens) == 6
    expect(buffered.timings?["predicted_n"]) == .int(5)
    expect(buffered.timings?["prompt_n"]) == .int(1)
  }

  func testIgnoringEOSSuppressesAllTerminalIDsBeforeSampling() {
    let unexpected: @Sendable (MLXVLMVideoGenerationEvent) -> Void = { _ in
      fail("A request without return_progress emitted prefill progress.")
    }
    let request = MLXVLMVideoCompletionRequest(chatText: "clip", videoURLs: [], ignoreEOS: true)
    let fixed = VideoGenerationSettings(
      request: request, stopIDs: [1, 2], unknownID: 3, emit: unexpected)
    expect(fixed.parameters.suppressedTokenIDs) == Set([1, 2, 3])
    expect(fixed.stopIDs).to(beEmpty())
    let ordinary = MLXVLMVideoCompletionRequest(chatText: "clip", videoURLs: [])
    let natural = VideoGenerationSettings(
      request: ordinary, stopIDs: [1, 2], unknownID: 3, emit: unexpected)
    expect(natural.parameters.prefill.progress == nil) == true
    expect(natural.parameters.suppressedTokenIDs).to(beEmpty())
    expect(natural.stopIDs) == Set([1, 2, 3])
  }

  func testVideoCompletionUsesOnlyTheRemainingIndexedContext() throws {
    expect(try VideoGenerationSettings.completionLimit(requested: 8, prompt: 67, context: 70)) == 3
    expect(try VideoGenerationSettings.completionLimit(requested: 2, prompt: 67, context: 70)) == 2
    expect(try VideoGenerationSettings.completionLimit(requested: 8, prompt: 70, context: 70))
      .to(throwError())
    expect(try VideoGenerationSettings.completionLimit(requested: 8, prompt: 70, context: nil)) == 8
  }

  func testVideoProgressUsesRequestLocalExpandedPositionsAndFinishesOnce() throws {
    let updates = Mutex<[MLXVLMVideoGenerationEvent]>([])
    let request = MLXVLMVideoCompletionRequest(
      chatText: "clip", videoURLs: [], returnProgress: true)
    let first = VideoGenerationSettings(request: request, stopIDs: [], unknownID: nil) { value in
      updates.withLock { $0.append(value) }
    }
    let second = VideoGenerationSettings(request: request, stopIDs: [], unknownID: nil) { value in
      updates.withLock { $0.append(value) }
    }
    expect(updates.withLock { $0.isEmpty }) == true
    let report = try XCTUnwrap(first.parameters.prefill.progress)
    report(0, 8)
    report(3, 8)
    report(3, 8)
    report(1, 8)
    report(4, 10)
    report(6, 8)
    report(8, 8)
    expect(updates.withLock { $0.count }) == 2
    first.progress?.finish(promptTokens: 5)
    first.progress?.finish(promptTokens: 5)
    report(7, 8)
    report(8, 8)
    second.progress?.finish(promptTokens: 4)
    let events = updates.withLock { $0 }
    var totals: [Int] = []
    var processed: [Int] = []
    var times: [Double] = []
    for case let .progress(total, count, timeMs) in events {
      totals.append(total)
      processed.append(count)
      times.append(timeMs)
    }
    expect(totals) == [8, 8, 8, 4]
    expect(processed) == [3, 6, 8, 4]
    expect(times.allSatisfy { $0.isFinite && $0 >= 0 }) == true
    expect(Array(times.prefix(3))) == times.prefix(3).sorted()
  }

  func testVideoStreamWithholdsOverlappingStopsAcrossFragments() {
    var matcher = VideoStopMatcher(["later", "bab!", "abab!"])
    var chunks: [String] = []
    func emit(_ text: String) { chunks.append(text) }
    let first = matcher.append("answer ab", emit: emit)
    expect(first) == false
    expect(chunks) == ["answer "]
    let second = matcher.append("abab", emit: emit)
    expect(second) == false
    expect(chunks) == ["answer ", "ab"]
    let matched = matcher.append("!discard later", emit: emit)
    expect(matched) == true
    _ = matcher.append("tail", emit: emit)
    matcher.finish(emit: emit)
    expect(chunks.joined()) == "answer ab"
    expect(matcher.stopSequence) == "abab!"
  }

  func testVideoStreamMatchesSplitUnicodeAndFlushesUnfinishedPrefixes() {
    var matcher = VideoStopMatcher(["🏳️", "END"])
    var result = ""
    func emit(_ text: String) { result += text }
    _ = matcher.append("猫🏳", emit: emit)
    expect(result) == "猫"
    let stopped = matcher.append("\u{fe0f}tail", emit: emit)
    expect(stopped) == true
    expect(matcher.stopSequence) == "🏳️"
    expect(result) == "猫"
    var partial = VideoStopMatcher(["END"])
    _ = partial.append(" EN", emit: emit)
    expect(result) == "猫 "
    partial.finish(emit: emit)
    expect(partial.stopSequence) == nil
    expect(result) == "猫 EN"
  }

  func testBufferedVideoReportsOnlyMatchedClientStops() throws {
    let request = MLXVLMVideoCompletionRequest(
      chatText: "describe", videoURLs: [], stopSequences: ["\nEND"])
    let metadata = MLXVLMVideoMetadata(request: request)
    func choice(_ sequence: String?) throws -> [String: JSONValue] {
      let info = MLXVLMVideoCompletionInfo(
        promptTokenCount: 4,
        generationTokenCount: 3,
        promptTime: 0.1,
        generateTime: 0.2,
        firstEmissionCount: 1,
        finishReason: "stop",
        stopSequence: sequence)
      let response = MLXVLMVideoChatCompletionResponse(
        model: "tiny", content: "answer", metadata: metadata, completionInfo: info)
      let encoded = try JSONEncoder().encode(response.choices)
      let choices = try JSONDecoder().decode([[String: JSONValue]].self, from: encoded)
      return try XCTUnwrap(choices.first)
    }
    let explicit = try choice("\nEND")
    expect(explicit["finish_reason"]) == .string("stop")
    expect(explicit["stop_sequence"]) == .string("\nEND")
    let natural = try choice(nil)
    expect(natural["finish_reason"]) == .string("stop")
    expect(natural["stop_sequence"]) == nil
  }

  func testRequestBuildsChatMessageWithVideoURLOnLastUserMessage() throws {
    let firstVideoURL = try makeTemporaryVideoFile()
    let secondVideoURL = try makeTemporaryVideoFile()
    let request = MLXVLMVideoCompletionRequest(
      messages: [
        .user("Earlier user turn.", videoURLs: [firstVideoURL]),
        .assistant("Earlier assistant turn."),
        .user("Describe this clip."),
      ],
      videoURLs: [secondVideoURL]
    )

    try request.validate()
    let input = request.makeUserInput()

    expect(input.videos.count) == 2
    guard case .chat(let chatMessages) = input.prompt else {
      fail("expected structured chat input")
      return
    }
    expect(chatMessages.count) == 3
    expect(chatMessages[0].videos.count) == 1
    expect(chatMessages[1].videos.count) == 0
    expect(chatMessages[2].videos.count) == 1
  }

  func testRequestRejectsInvalidInputsBeforeMLXRuntime() throws {
    let videoURL = try makeTemporaryVideoFile()

    expect {
      try MLXVLMVideoCompletionRequest(
        chatText: "Describe.",
        videoURLs: [videoURL],
        fps: 0
      ).validate()
    }.to(throwError(MLXVLMVideoBackendError.invalidFPS(0)))

    expect {
      try MLXVLMVideoCompletionRequest(
        chatText: "Describe.",
        videoURLs: [videoURL],
        maxFrames: 0
      ).validate()
    }.to(throwError(MLXVLMVideoBackendError.invalidMaxFrames(0)))

    expect {
      try MLXVLMVideoCompletionRequest(
        chatText: "Describe.",
        videoURLs: [],
        maxTokens: 0
      ).validate()
    }.to(throwError(MLXVLMVideoBackendError.invalidMaxTokens(0)))

    let remoteURL = try XCTUnwrap(URL(string: "https://localhost/video.mov"))
    expect {
      try MLXVLMVideoCompletionRequest(
        chatText: "Describe.",
        videoURLs: [remoteURL]
      ).validate()
    }.to(throwError(MLXVLMVideoBackendError.nonFileVideoURL(remoteURL)))
  }

  func testResponseUsesOpenAICompatibleChatShape() throws {
    let videoURL = try makeTemporaryVideoFile()
    let request = MLXVLMVideoCompletionRequest(
      chatText: "Describe.", videoURLs: [videoURL], fps: 1, maxFrames: 8)
    let metadata = MLXVLMVideoMetadata(request: request)
    let completionInfo = MLXVLMVideoCompletionInfo(
      info: GenerateCompletionInfo(
        promptTokenCount: 11,
        generationTokenCount: 7,
        promptTime: 0.5,
        generationTime: 1.0,
        stopReason: .length
      ),
      firstEmissionCount: 3
    )

    let response = MLXVLMVideoChatCompletionResponse(
      model: "local-vlm",
      content: "A short answer.",
      metadata: metadata,
      completionInfo: completionInfo,
      id: "chatcmpl-test",
      created: 1
    )

    expect(response.object) == "chat.completion"
    expect(response.choices.first?.message.role) == "assistant"
    expect(response.choices.first?.message.content) == "A short answer."
    expect(response.choices.first?.finishReason) == "length"
    expect(response.usage?.promptTokens) == 11
    expect(response.usage?.completionTokens) == 7
    expect(response.usage?.totalTokens) == 18

    struct Reply: Decodable {
      let choices: [MLXVLMVideoChatCompletionResponse.Choice]
      let usage: MLXVLMVideoChatCompletionResponse.Usage
      let timings: [String: Double]
      let metadata: [String: Double]
    }
    let decoded = try JSONDecoder().decode(Reply.self, from: JSONEncoder().encode(response))
    expect(decoded.choices) == response.choices
    expect(decoded.usage) == response.usage
    expect(decoded.timings) == [
      "prompt_n": 11, "cache_n": 0, "predicted_n": 7,
      "prompt_ms": 500, "predicted_ms": 1_000,
      "prompt_per_second": 22, "predicted_per_second": 4,
    ]
    expect(decoded.metadata["video_count"]) == 1
    expect(decoded.metadata["requested_fps"]) == 1.0
    expect(decoded.metadata["requested_max_frames"]) == 8
  }

  private func makeTemporaryVideoFile() throws -> URL {
    let directory = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let fileURL = directory.appendingPathComponent("clip.mov")
    try Data([0x00, 0x00, 0x00, 0x14]).write(to: fileURL)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    return fileURL
  }
}

// MARK: - BytePrompt

private struct BytePrompt: MLXLMCommon.Tokenizer, UserInputProcessor {
  static let bytes = Array("QA猫!Z".utf8)
  let bosToken: String? = nil
  let eosToken: String? = nil
  let unknownToken: String? = nil

  func prepare(input: UserInput) throws -> LMInput {
    guard !input.videos.isEmpty else { throw MLXVLMVideoBackendError.emptyVideoURLs }
    return LMInput(tokens: MLXArray([0]))
  }

  func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
    text.utf8.compactMap { Self.bytes.firstIndex(of: $0) }
  }

  func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
    String(bytes: tokenIds.map { Self.bytes[$0] }, encoding: .utf8) ?? "\u{fffd}"
  }

  func convertTokenToId(_ token: String) -> Int? { encode(text: token).first }
  func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }

  func applyChatTemplate(
    messages _: [MLXLMCommon.Message],
    tools _: [MLXLMCommon.ToolSpec]?,
    additionalContext _: MLXLMCommon.Message?
  ) throws -> [Int] {
    throw MLXLMCommon.TokenizerError.missingChatTemplate
  }
}

// MARK: - NextByte

private final class NextByte: Module, LanguageModel {
  func prepare(
    _ input: LMInput, cache _: [KVCache], state _: LMOutput.State?, prefill _: PrefillParameters
  ) -> PrepareResult {
    .tokens(input.text)
  }

  func newCache(parameters _: GenerateParameters?) -> [KVCache] { [] }

  func callAsFunction(_ inputs: MLXArray, cache _: [KVCache]?) -> MLXArray {
    let next = inputs.expandedDimensions(axis: -1) + 1
    return (next .== MLXArray(0..<BytePrompt.bytes.count)).asType(.float32)
  }
}
