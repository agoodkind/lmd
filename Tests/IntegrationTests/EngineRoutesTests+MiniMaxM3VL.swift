//
//  EngineRoutesTests+MiniMaxM3VL.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMControl
import SwiftLMCore
import XCTest

extension EngineRoutesTests {
  private static let model = "fixture/minimax-m3-vl"
  private static let chatPath = "/v1/chat/completions"
  private static let imagePromptTokens = 10
  private static let textPromptTokens = 4
  private static let completionLimit = 8
  private static let videoFPS = 1.0
  private static let videoFrameCount = 2
  private static let successStatus = 200
  private static let invalidRequestStatus = 400
  private static let loadAcceptedStatus = 202
  private static let contextLength = 128
  private static let prefillSize = 3
  private static let silenceWAV = "UklGRiYAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQIAAAAAAA=="

  func testReducedMiniMaxAcceptsImagesAndVideoAndRejectsAudio() async throws {
    let (base, fixture) = try localFixture()
    let catalog: Catalog = try await Self.miniMaxRequest(base, path: "/v1/models")
    let entry = try XCTUnwrap(catalog.data.first { $0.id == Self.model })
    expect(entry.kind) == "chat"
    expect(entry.capabilities)
      == ModelCapabilities(
        vision: true, video: true, videoSamplingFPS: Self.videoFPS)

    let load = ModelLoadRequest(
      model: Self.model,
      contextLength: Self.contextLength,
      chat: ChatLoadOptions(prefillSize: Self.prefillSize, parallel: 1))
    let loaded: ModelLoadResponse = try await Self.miniMaxRequest(
      base,
      path: "/api/v1/models/load",
      body: JSONEncoder().encode(load),
      status: Self.loadAcceptedStatus)
    addTeardownBlock { [base, identifier = loaded.instanceID] in
      let body = try JSONEncoder().encode(ModelUnloadRequest(identifier: identifier))
      let _: ModelUnloadResponse = try await Self.miniMaxRequest(
        base, path: "/api/v1/models/unload", body: body)
    }
    try await Self.verifyMiniMaxMedia(base, fixture: fixture)
  }

  private static func verifyMiniMaxMedia(_ base: URL, fixture: URL) async throws {
    let image: Reply = try await miniMaxRequest(
      base,
      path: Self.chatPath,
      body: Data(contentsOf: fixture.appendingPathComponent("image-request.json")))
    expect(image.usage.promptTokens) == Self.imagePromptTokens
    expect(image.usage.completionTokens) == Self.completionLimit
    expect(try XCTUnwrap(image.choices.first).message.content) == "jFvWYYFP"

    let clip = fixture.appendingPathComponent("red.mp4")
    let video: Reply = try await miniMaxRequest(
      base,
      path: Self.chatPath,
      body: Self.chatBody(
        part: .init(
          type: "video_url",
          videoURL: .init(url: clip, fps: Self.videoFPS, maxFrames: Self.videoFrameCount))))
    expect(video.metadata?.sampledFrameCount) == Self.videoFrameCount
    expect(video.usage.promptTokens) > Self.textPromptTokens
    expect(video.usage.completionTokens) > 0
    expect(try XCTUnwrap(video.choices.first).message.content).notTo(beEmpty())

    let audio: MiniMaxRejection = try await miniMaxRequest(
      base,
      path: Self.chatPath,
      body: Self.chatBody(
        part: .init(type: "input_audio", inputAudio: .init(data: Self.silenceWAV, format: "wav"))),
      status: Self.invalidRequestStatus)
    expect(audio.error.type) == "invalid_request_error"
    expect(audio.error.message).to(contain("supports text and image_url parts only"))
  }

  private func localFixture() throws -> (URL, URL) {
    let environment = ProcessInfo.processInfo.environment
    guard let fixture = environment["LMD_MINIMAX_FIXTURE_DIR"] else {
      throw XCTSkip("Export the MiniMax fixture and set LMD_MINIMAX_FIXTURE_DIR.")
    }
    let service = environment["LMD_CONTROL_SERVICE"] ?? environment["LMD_TEST_HUB_SERVICE"]
    guard environment["LMD_XPC_USE_LAUNCHD_DAEMON"] == "1",
      service?.hasPrefix("io.goodkind.lmd.control.test") == true,
      let value = environment["LMD_TEST_BASE_URL"], let url = URL(string: value),
      url.scheme == "http", let host = url.host,
      ["localhost", "127.0.0.1", "[::1]"].contains(host), url.port != nil, url.user == nil,
      url.password == nil, url.query == nil, url.fragment == nil,
      url.path.isEmpty || url.path == "/", fixture.hasPrefix("/")
    else {
      throw XCTSkip("Use an isolated launchd test broker and an absolute MiniMax fixture path.")
    }
    return (url, URL(fileURLWithPath: fixture, isDirectory: true))
  }

  private static func chatBody(part: MiniMaxPart) throws -> Data {
    try JSONEncoder().encode(
      MiniMaxRequest(
        model: model,
        messages: [.init(role: "user", content: [part, .init(type: "text", text: "Look")])],
        maxTokens: completionLimit,
        temperature: 0))
  }

  private static func miniMaxRequest<Body: Decodable>(
    _ base: URL, path: String, body: Data? = nil, status: Int = successStatus
  ) async throws -> Body {
    let url = try XCTUnwrap(URL(string: path, relativeTo: base)?.absoluteURL)
    var request = URLRequest(url: url)
    if let body {
      request.httpMethod = "POST"
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
      request.httpBody = body
    }
    let (data, response) = try await URLSession.shared.data(for: request)
    let actual = try XCTUnwrap(response as? HTTPURLResponse).statusCode
    guard actual == status else {
      throw MiniMaxUnexpectedStatus(path: path, expected: status, actual: actual)
    }
    return try JSONDecoder().decode(Body.self, from: data)
  }

  private struct MiniMaxUnexpectedStatus: LocalizedError {
    let path: String
    let expected: Int
    let actual: Int

    var errorDescription: String? {
      "Expected HTTP \(expected) for \(path). The broker returned HTTP \(actual)."
    }
  }

  private struct Catalog: Decodable {
    let data: [Entry]

    struct Entry: Decodable {
      let id: String
      let kind: String
      let capabilities: ModelCapabilities
    }
  }

  private struct Reply: Decodable {
    let choices: [Choice]
    let usage: MiniMaxUsage
    let metadata: Metadata?

    struct Choice: Decodable {
      let message: Message
    }

    struct Message: Decodable {
      let content: String
    }

  }

  private struct MiniMaxUsage: Decodable {
    let promptTokens: Int
    let completionTokens: Int

    enum CodingKeys: String, CodingKey {
      case promptTokens = "prompt_tokens"
      case completionTokens = "completion_tokens"
    }
  }

  private struct Metadata: Decodable {
    let sampledFrameCount: Int?

    enum CodingKeys: String, CodingKey {
      case sampledFrameCount = "sampled_frame_count"
    }
  }

  private struct MiniMaxRejection: Decodable {
    let error: Detail

    struct Detail: Decodable {
      let type: String
      let message: String
    }
  }
}

// MARK: - MiniMaxRequest

private struct MiniMaxRequest: Encodable {
  let model: String
  let messages: [MiniMaxMessage]
  let maxTokens: Int
  let temperature: Int

  enum CodingKeys: String, CodingKey {
    case model
    case messages
    case maxTokens = "max_tokens"
    case temperature
  }
}

// MARK: - MiniMaxMessage

private struct MiniMaxMessage: Encodable {
  let role: String
  let content: [MiniMaxPart]
}

// MARK: - MiniMaxPart

private struct MiniMaxPart: Encodable {
  let type: String
  var text: String?
  var videoURL: MiniMaxVideo?
  var inputAudio: MiniMaxAudio?

  enum CodingKeys: String, CodingKey {
    case type
    case text
    case videoURL = "video_url"
    case inputAudio = "input_audio"
  }
}

// MARK: - MiniMaxVideo

private struct MiniMaxVideo: Encodable {
  let url: URL
  let fps: Double
  let maxFrames: Int

  enum CodingKeys: String, CodingKey {
    case url
    case fps
    case maxFrames = "max_frames"
  }
}

// MARK: - MiniMaxAudio

private struct MiniMaxAudio: Encodable {
  let data: String
  let format: String
}
