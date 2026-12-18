//
//  Qwen35VideoSmokeTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Nimble
import SwiftLMBackend
import XCTest

private let log = AppLogger.logger(category: "Qwen35VideoSmokeTests")

final class Qwen35VideoSmokeTests: XCTestCase {
  func testReducedQwen35VideoSmokeFixture() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_QWEN35_VIDEO_SMOKE_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_QWEN35_VIDEO_SMOKE_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_QWEN35_VIDEO_SMOKE_FIXTURE_DIR to the exported fixture.") }

    let folder = URL(fileURLWithPath: path, isDirectory: true)
    let clip = folder.appendingPathComponent("red.mp4")
    let fps = 1.0
    let maxFrames = 16
    let maxTokens = 4
    let frames = try await sampledVideoFrames(
      originalURL: clip,
      targetFPS: fps,
      maxFrames: maxFrames
    )
    expect(frames.count) == 2
    let modelName = "Qwen35-Video-Smoke"
    let model = try MLXVLMVideoModelDescriptor(
      id: modelName,
      displayName: modelName,
      path: folder.appendingPathComponent(modelName).path
    )
    let backend = MLXVLMVideoBackend(model: model)
    addTeardownBlock { await backend.shutdown() }
    let prompt = "Describe the visible motion in this video in one concise sentence."
    let request = MLXVLMVideoCompletionRequest(
      chatText: prompt,
      videoURLs: [clip],
      fps: fps,
      maxFrames: maxFrames,
      maxTokens: maxTokens,
      temperature: 0
    ).replacingVideos([.frames(frames)], sampledFrameCount: frames.count, sampledFPS: fps)
    let reply = try await backend.complete(request)
    let choice = try XCTUnwrap(reply.choices.first)
    let usage = try XCTUnwrap(reply.usage)
    let templateSuffix = 1
    let videoDelimiters = 2
    let mergedVideoTokens = 1
    expect(usage.promptTokens) == prompt.utf8.count + templateSuffix + videoDelimiters
      + mergedVideoTokens
    expect(usage.completionTokens) == maxTokens
    expect(choice.finishReason) == "length"
    expect(choice.message.content) == "AAAA"
    expect(reply.metadata.sampledFrameCount) == 2
    log.debug("video.fixture_completed frames=\(frames.count, privacy: .public)")
  }
}
