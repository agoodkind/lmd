//
//  ResponsesStream.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ResponsesStream")

struct ResponsesStream {
  private typealias Fields = OpenAIResponses.Fields
  private typealias Events = AsyncThrowingStream<BackendStreamEvent, Error>

  private let sink: Events.Continuation
  private var output: ResponseOutput
  private var sequence = 0
  private var openIndex: Int?
  private var pending = Data()

  static func convert(
    _ source: AsyncThrowingStream<BackendStreamEvent, Error>,
    request: OpenAIResponses.Prepared,
    storage: OpenAIResponses
  ) -> AsyncThrowingStream<BackendStreamEvent, Error> {
    Events { sink in
      let task = Task {
        var stream = Self(sink: sink, output: ResponseOutput(request: request))
        do {
          try stream.emit("response.created", ["response": .object(request.attributes)])
          try stream.emit("response.in_progress", ["response": .object(request.attributes)])
          for try await event in source {
            try Task.checkCancellation()
            try stream.consume(encodeBackendStreamEvent(event), response: request.attributes)
          }
          try Task.checkCancellation()
          guard stream.pending.isEmpty else { throw OpenAIResponses.Failure.backend }
          let fields = try stream.output.finalize(request)
          _ = try await storage.save(fields, request: request, assistant: stream.output.assistant)
          try stream.closeItems()
          try stream.emit("response.\(stream.output.status)", ["response": .object(fields)])
          sink.finish()
        } catch {
          log.error("responses.stream_failed")
          var fields = request.attributes
          fields["status"] = .string("failed")
          fields["error"] = .object([
            "code": .string("server_error"), "message": .string("Cannot complete the response."),
          ])
          do {
            try stream.emit("response.failed", ["response": .object(fields)])
            sink.finish()
          } catch {
            log.error("responses.stream_error_encoding_failed")
            sink.finish(throwing: error)
          }
        }
      }
      sink.onTermination = { @Sendable _ in task.cancel() }
    }
  }

  private mutating func consume(_ data: Data, response: Fields) throws {
    pending.append(data)
    let newline: UInt8 = 10
    while let end = pending.firstIndex(of: newline) {
      let line = pending[..<end]
      pending.removeSubrange(...end)
      let prefix = "data:".utf8
      guard line.starts(with: prefix) else { continue }
      let dataLine = Data(line.dropFirst(prefix.count))
      if dataLine.starts(with: " [DONE]".utf8) || dataLine.starts(with: "[DONE]".utf8) { continue }
      let chunk = try OpenAIResponses.Completion.decode(dataLine)
      let changes = try output.append(chunk)
      if let progress = chunk.promptProgress {
        try emit(
          "response.in_progress",
          ["response": .object(response), "prompt_progress": progress.value])
      }
      for change in changes {
        try append(change)
      }
    }
  }

  private mutating func append(_ change: ResponseOutput.Change) throws {
    let part = output.parts[change.index]
    let kind = part.reasoning ? "reasoning_summary" : "content"
    if openIndex != change.index {
      try closePart(status: "completed")
      openIndex = change.index
      try emit(
        "response.output_item.added",
        [
          "output_index": .int(change.index), "item": part.item(status: "in_progress"),
        ])
      if !output.hidesText(at: change.index) {
        try partEvent("response.\(kind)_part.added", ["part": part.content("")])
      }
    }
    guard !output.hidesText(at: change.index) else { return }
    let event = part.reasoning ? "reasoning_summary_text" : "output_text"
    var attributes: Fields = ["delta": .string(change.delta)]
    if !part.reasoning { attributes["logprobs"] = .array([]) }
    try partEvent("response.\(event).delta", attributes)
  }

  private mutating func closePart(status: String) throws {
    guard let index = openIndex else { return }
    let part = output.parts[index]
    if !output.hidesText(at: index) {
      let event = part.reasoning ? "reasoning_summary_text" : "output_text"
      let kind = part.reasoning ? "reasoning_summary" : "content"
      var attributes: Fields = ["text": .string(part.text)]
      if !part.reasoning { attributes["logprobs"] = .array([]) }
      try partEvent("response.\(event).done", attributes)
      try partEvent("response.\(kind)_part.done", ["part": part.content(part.text)])
    }
    let item = try output.item(at: index, status: status)
    try emit(
      "response.output_item.done",
      [
        "output_index": .int(index), "item": item,
      ])
    openIndex = nil
  }

  private mutating func closeItems() throws {
    try closePart(status: output.status)
    var index = output.parts.count
    for call in output.functions {
      try emit(
        "response.output_item.added",
        [
          "output_index": .int(index), "item": call.item(status: "in_progress"),
        ])
      var attributes: Fields = [
        "output_index": .int(index), "item_id": .string(call.itemID),
      ]
      if let input = call.customInput {
        attributes["delta"] = .string(input)
        try emit("response.custom_tool_call_input.delta", attributes)
        attributes["input"] = attributes.removeValue(forKey: "delta")
        try emit("response.custom_tool_call_input.done", attributes)
      } else {
        attributes["delta"] = .string(call.arguments)
        try emit("response.function_call_arguments.delta", attributes)
        attributes["arguments"] = attributes.removeValue(forKey: "delta")
        attributes["name"] = .string(call.name)
        attributes["namespace"] = call.namespace.map(JSONValue.string)
        try emit("response.function_call_arguments.done", attributes)
      }
      try emit(
        "response.output_item.done",
        [
          "output_index": .int(index), "item": call.item(status: output.status),
        ])
      index += 1
    }
  }

  private mutating func partEvent(_ type: String, _ attributes: Fields) throws {
    guard let index = openIndex else { throw OpenAIResponses.Failure.backend }
    let part = output.parts[index]
    var event = attributes
    event["item_id"] = .string(part.id)
    event["output_index"] = .int(index)
    event[part.reasoning ? "summary_index" : "content_index"] = .int(0)
    try emit(type, event)
  }
  private mutating func emit(_ type: String, _ attributes: Fields) throws {
    var event = attributes
    event["type"] = .string(type)
    event["sequence_number"] = .int(sequence)
    sequence += 1
    var frame = Data("event: \(type)\ndata: ".utf8)
    frame.append(try JSONEncoder().encode(event))
    frame.append(contentsOf: "\n\n".utf8)
    sink.yield(.rawBytes(frame))
  }
}
