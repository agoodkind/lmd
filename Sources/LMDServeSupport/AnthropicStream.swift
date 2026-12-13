//
//  AnthropicStream.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "AnthropicStream")

struct AnthropicStream {
  private typealias Fields = AnthropicMessages.Fields
  private typealias Completion = AnthropicMessages.Completion
  private typealias Events = AsyncThrowingStream<BackendStreamEvent, Error>

  private struct Call {
    var id: String?
    var name = ""
    var fragments: [String] = []
  }

  private let model: String
  private let sink: Events.Continuation
  private let encryption: ResponseReasoning?
  private var bytes = Data()
  private var messageID: String?
  private var hiddenThinking = ""
  private var activeBlock: String?
  private var nextIndex = 0
  private var calls: [Int: Call] = [:]
  private var usage: Completion.Usage?
  private var timings: Fields?
  private var stopFields: Fields?

  static func convert(
    _ source: AsyncThrowingStream<BackendStreamEvent, Error>,
    model: String,
    encryption: ResponseReasoning? = nil
  ) -> AsyncThrowingStream<BackendStreamEvent, Error> {
    Events { sink in
      let task = Task {
        var stream = Self(model: model, sink: sink, encryption: encryption)
        do {
          for try await event in source {
            try Task.checkCancellation()
            try stream.consume(encodeBackendStreamEvent(event))
          }
          try stream.finish()
          sink.finish()
        } catch {
          log.error("messages.stream_failed")
          do {
            let failure = AnthropicMessages.failure(
              type: "api_error", message: "The chat stream ended without a valid response.")
            try stream.emit("error", failure)
            sink.finish()
          } catch {
            log.error("messages.stream_error_encoding_failed")
            sink.finish(throwing: error)
          }
        }
      }
      sink.onTermination = { @Sendable _ in task.cancel() }
    }
  }

  // SwiftLM writes one data line per SSE event. Decode only complete lines because
  // the transport can split a UTF-8 character between chunks.
  private mutating func consume(_ data: Data) throws {
    bytes.append(data)
    let newline: UInt8 = 10
    while let end = bytes.firstIndex(of: newline) {
      let line = bytes[..<end]
      bytes.removeSubrange(...end)
      let prefix = "data:".utf8
      guard line.starts(with: prefix) else { continue }
      let payload = Data(line.dropFirst(prefix.count))
      if payload.starts(with: " [DONE]".utf8) || payload.starts(with: "[DONE]".utf8) { continue }
      try append(Completion.decode(payload))
    }
  }

  private mutating func append(_ chunk: Completion) throws {
    if let failure = chunk.error { throw AnthropicMessages.Invalid(failure.message) }
    if let counts = chunk.usage { usage = counts }
    if let metrics = chunk.timings { timings = metrics }
    let choice = chunk.choices?.first
    guard choice != nil || chunk.promptProgress != nil else { return }
    if messageID == nil {
      guard let id = chunk.id else { throw AnthropicMessages.Invalid("Missing response ID.") }
      let message = AnthropicMessages.message(id: id, model: model, usage: usage)
      try emit("message_start", ["message": .object(message)])
      messageID = id
    }
    if let progress = chunk.promptProgress {
      try emit("ping", ["prompt_progress": progress.value])
    }
    if let delta = choice?.delta { try append(delta) }
    if let choice, let reason = choice.finishReason {
      stopFields = try AnthropicMessages.stopFields(reason, sequence: choice.stopSequence)
    }
  }

  private mutating func append(_ delta: Completion.Output) throws {
    try appendPart(delta.reasoningContent, type: "thinking")
    try appendPart(delta.content, type: "text")
    for call in delta.toolCalls ?? [] {
      guard let index = call.index else { throw AnthropicMessages.Invalid("Missing tool index.") }
      if let id = call.id { calls[index, default: Call()].id = id }
      if let name = call.function?.name { calls[index, default: Call()].name += name }
      if let fragment = call.function?.arguments {
        calls[index, default: Call()].fragments.append(fragment)
      }
    }
  }

  private mutating func appendPart(_ value: String?, type: String) throws {
    guard let value, !value.isEmpty else { return }
    if activeBlock != type {
      try closeBlock()
      let block: JSONValue =
        type == "thinking"
        ? AnthropicMessages.thinkingBlock("")
        : .object(["type": .string("text"), "text": .string("")])
      try emit("content_block_start", ["index": .int(nextIndex), "content_block": block])
      activeBlock = type
    }
    if type == "thinking", encryption != nil {
      hiddenThinking += value
      return
    }
    try emitDelta(type, value: value)
  }

  private func emitDelta(_ type: String, value: String) throws {
    try emit(
      "content_block_delta",
      [
        "index": .int(nextIndex),
        "delta": .object(["type": .string("\(type)_delta"), type: .string(value)]),
      ])
  }

  private mutating func closeBlock() throws {
    guard activeBlock != nil else { return }
    if activeBlock == "thinking", let encryption, let messageID {
      let signature = try encryption.seal(hiddenThinking, id: messageID)
      hiddenThinking = ""
      try emitDelta("signature", value: signature)
    }
    try emit("content_block_stop", ["index": .int(nextIndex)])
    nextIndex += 1
    activeBlock = nil
  }

  private mutating func finish() throws {
    guard messageID != nil, let stopFields, bytes.isEmpty else {
      throw AnthropicMessages.Invalid("Incomplete backend stream.")
    }
    try closeBlock()
    // Chat Completions can interleave several calls. Messages requires consecutive blocks.
    for (offset, key) in calls.keys.sorted().enumerated() {
      guard let call = calls[key], let id = call.id, !call.name.isEmpty else {
        throw AnthropicMessages.Invalid("Incomplete tool call.")
      }
      let index = JSONValue.int(offset + nextIndex)
      _ = try JSONDecoder().decode(Fields.self, from: Data(call.fragments.joined().utf8))
      let block = try AnthropicMessages.toolBlock(id: id, name: call.name, arguments: "{}")
      try emit("content_block_start", ["index": index, "content_block": block])
      for fragment in call.fragments {
        try emit(
          "content_block_delta",
          [
            "index": index,
            "delta": .object([
              "type": .string("input_json_delta"), "partial_json": .string(fragment),
            ]),
          ])
      }
      try emit("content_block_stop", ["index": index])
    }
    var final: Fields = [
      "delta": .object(stopFields),
      "usage": usage?.value ?? .object(["output_tokens": .int(0)]),
    ]
    final["timings"] = timings.map(JSONValue.object)
    try emit("message_delta", final)
    try emit("message_stop", [:])
  }

  private func emit(_ type: String, _ fields: Fields) throws {
    var event = fields
    event["type"] = .string(type)
    var data = Data("event: \(type)\ndata: ".utf8)
    data.append(try JSONEncoder().encode(event))
    data.append(contentsOf: "\n\n".utf8)
    sink.yield(.rawBytes(data))
  }
}
