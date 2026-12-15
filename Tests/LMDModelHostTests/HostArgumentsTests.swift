import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import lmd_model_host

final class HostArgumentsTests: XCTestCase {
  func testParsesAllFields() {
    let args = HostArguments.parse([
      "--model", "/models/arctic",
      "--kind", "embedding",
      "--host-service", "io.goodkind.lmd.host",
    ])
    expect(args?.modelPath) == "/models/arctic"
    expect(args?.kind) == .embedding
    expect(args?.hostService) == "io.goodkind.lmd.host"
    expect(args?.swiftLMBinaryPath) == nil
    expect(args?.swiftLMLogPath) == nil
    expect(args?.contextLength) == nil
    expect(args?.videoSamplingFPS) == nil
  }

  func testParsesVideoSamplingFPS() {
    let args = HostArguments.parse([
      "--model", "/models/qwen-vl",
      "--kind", "video",
      "--host-service", "io.goodkind.lmd.host",
      "--video-sampling-fps", "2.0",
    ])
    expect(args?.modelPath) == "/models/qwen-vl"
    expect(args?.kind) == .video
    expect(args?.videoSamplingFPS) == 2.0
  }

  func testChatOptionsSurviveHostParsing() throws {
    let base = ["--model", "/a", "--kind", "chat", "--host-service", "svc", "--chat-options"]
    let options = #"{"draft_model":"/tiny draft","prefill_size":64}"#
    let args = try XCTUnwrap(HostArguments.parse(base + [options]))
    expect(args.chatOptions?.swiftLMArguments(for: args.modelPath)) == [
      "--draft-model", "/tiny draft", "--prefill-size", "64",
    ]
    expect(HostArguments.parse(base + ["invalid"])) == nil
  }

  func testFlushesShortEventsBeforeStreamEnds() {
    var boundary = ChatStreamBoundary()
    let first = "data: a\r\n\r\n"
    let second = "data: b\n\n"
    let stream = (first + second + "data: c").utf8
    let positions = stream.enumerated().compactMap { offset, byte in
      boundary.consumed(byte) ? offset + 1 : nil
    }
    expect(positions) == [first.utf8.count, first.utf8.count + second.utf8.count]
  }

  func testParsesChatSwiftLMFields() {
    let args = HostArguments.parse([
      "--model", "/models/qwen",
      "--kind", "chat",
      "--host-service", "io.goodkind.lmd.host",
      "--swiftlm-binary", "/usr/local/bin/SwiftLM",
      "--swiftlm-log-path", "/tmp/swiftlm.log",
      "--context-length", "8192",
      "--max-prompt-tokens", "4096",
    ])
    expect(args?.modelPath) == "/models/qwen"
    expect(args?.kind) == .chat
    expect(args?.swiftLMBinaryPath) == "/usr/local/bin/SwiftLM"
    expect(args?.swiftLMLogPath) == "/tmp/swiftlm.log"
    expect(args?.contextLength) == 8_192
    expect(args?.promptLimit) == 4_096
  }

  func testRejectsInvalidPromptLimits() {
    for value in ["", "0", "-1", "bad"] {
      let arguments = [
        "--model", "/m", "--kind", "chat", "--host-service", "svc", "--max-prompt-tokens", value,
      ]
      expect(HostArguments.parse(arguments)) == nil
    }
  }

  func testParsesEmbeddingTuningFlags() {
    let args = HostArguments.parse([
      "--model", "/m", "--kind", "embedding", "--host-service", "svc",
      "--mlx-cache-limit-bytes", "8589934592",
      "--embed-slot-budget", "23552",
      "--embed-max-rows", "256",
      "--embed-priority-max-inputs", "2",
      "--embed-priority-max-tokens", "2048",
      "--embed-slice-max-tokens", "512",
      "--embed-priority-lane", "1",
      "--embed-max-forwards", "1",
    ])
    expect(args?.mlxCacheLimitBytes) == 8_589_934_592
    expect(args?.embedSlotBudget) == 23_552
    expect(args?.embedMaxRows) == 256
    expect(args?.embedPriorityMaxInputs) == 2
    expect(args?.embedPriorityMaxTokens) == 2_048
    expect(args?.embedSliceMaxTokens) == 512
    expect(args?.embedPriorityLane) == true
    expect(args?.embedMaxForwards) == 1
  }

  func testEmbeddingTuningFlagsAreOptional() {
    let args = HostArguments.parse([
      "--model", "/m", "--kind", "embedding", "--host-service", "svc",
    ])
    expect(args).toNot(beNil())
    expect(args?.mlxCacheLimitBytes).to(beNil())
    expect(args?.embedSlotBudget).to(beNil())
    expect(args?.embedPriorityLane) == true
    expect(args?.embedSliceMaxTokens) == nil
    expect(args?.embeddingRuntimeTuning().sliceMaxTokens) == 512
  }

  func testSliceMaxTokensFlagSetsTheRuntimeTuning() {
    let args = HostArguments.parse([
      "--model", "/m", "--kind", "embedding", "--host-service", "svc",
      "--embed-slice-max-tokens", "128",
    ])
    expect(args?.embeddingRuntimeTuning().sliceMaxTokens) == 128
  }

  func testRejectsUnknownKind() {
    let args = HostArguments.parse([
      "--model", "/m", "--kind", "bogus", "--host-service", "s",
    ])
    expect(args) == nil
  }

  func testRejectsMissingField() {
    let args = HostArguments.parse(["--model", "/m", "--kind", "chat"])
    expect(args) == nil
  }
}
