//
//  ServerReply.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import HTTPTypes
import Hummingbird
import MLXLMCommon
import NIOCore
import os

@testable import SwiftLM

enum ServerReply {
  struct Reply: Decodable {
    let choices: [Choice]
    let usage: Usage?
  }

  struct Choice: Decodable {
    let message: Output?
    let delta: Output?
  }

  struct Output: Decodable {
    let content: String?
  }

  struct Usage: Decodable {
    let promptTokens: Int
    let details: Details

    enum CodingKeys: String, CodingKey {
      case promptTokens = "prompt_tokens"
      case details = "prompt_tokens_details"
    }
  }

  struct Details: Decodable {
    let cachedTokens: Int

    enum CodingKeys: String, CodingKey { case cachedTokens = "cached_tokens" }
  }

  private struct Collector: ResponseBodyWriter {
    let sink: OSAllocatedUnfairLock<Data>

    mutating func write(_ buffer: ByteBuffer) {
      sink.withLock { $0.append(contentsOf: buffer.readableBytesView) }
    }

    consuming func finish(_: HTTPFields?) {
      // The handler does not send trailing headers.
    }
  }

  static func chat(
    _ body: String, container: ModelContainer, config: ServerConfig, promptCache: PromptCache
  ) async throws -> [Reply] {
    let head = HTTPRequest(
      method: .post, scheme: "http", authority: "localhost", path: "/v1/chat/completions")
    let response = try await handleChatCompletion(
      request: Request(head: head, body: .init(buffer: ByteBuffer())),
      bodyData: Data(body.utf8),
      config: config,
      container: container,
      semaphore: AsyncSemaphore(limit: 1),
      stats: ServerStats(),
      promptCache: promptCache)
    let sink = OSAllocatedUnfairLock(initialState: Data())
    try await response.body.write(Collector(sink: sink))
    let data = sink.withLock { $0 }
    let decoder = JSONDecoder()
    let prefix = "data: "
    let events = data.split(separator: UInt8(ascii: "\n"))
      .filter { $0.starts(with: Data((prefix + "{").utf8)) }
    if events.isEmpty { return [try decoder.decode(Reply.self, from: data)] }
    return try events.map { event in
      try decoder.decode(Reply.self, from: event.dropFirst(prefix.count))
    }
  }
}
