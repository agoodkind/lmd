//
//  GuidedChatResponse.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import Foundation
import Hummingbird
import LMDServing
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "GuidedChatResponse")

// MARK: - GuidedChatResponse

struct GuidedChatResponse: Sendable {
  let generation: GuidedChat
  let container: ModelContainer
  let input: LMInput
  let prefill: PrefillParameters
  let model: String
  let slot: GenerationSlot
  let stats: ServerStats
  let started: Date
  let preparation: GenerationSlot?

  private var promptCount: Int { input.text.tokens.size }

  private var firstEmission: @Sendable (Int) -> Void {
    { [slot] count in slot.textCounts.emitted(generated: count) }
  }

  func buffered() async throws -> Response {
    defer {
      preparation?.release()
      slot.release()
    }
    let result: GuidedChat.Result
    do {
      result = try await generation.generate(
        input: input,
        container: container,
        prefill: prefill,
        firstEmission: firstEmission,
        beforeNextToken: slot.permit?.beforeNextToken()
      ) { _ in
        // Buffered requests return all text in one reply.
      }
    } catch {
      await slot.finishStats(
        fallback: stats, tokens: 0, duration: Date().timeIntervalSince(started))
      throw error
    }
    let timings = slot.timings(prompt: promptCount, generated: result.count)
    let duration = Date().timeIntervalSince(started)
    await slot.finishStats(fallback: stats, tokens: result.count, duration: duration)
    let message = AssistantMessage(
      role: "assistant",
      content: result.call == nil ? result.content : nil,
      toolCalls: result.call.map { [$0] })
    let response = ChatCompletionResponse(
      id: "chatcmpl-\(UUID().uuidString)",
      model: model,
      created: Int(Date().timeIntervalSince1970),
      choices: [Choice(index: 0, message: message, finishReason: result.reason)],
      usage: TokenUsage(
        promptTokens: promptCount,
        completionTokens: result.count,
        totalTokens: promptCount + result.count,
        details: .miss),
      timings: timings)
    let data = try JSONEncoder().encode(response)
    return Response(
      status: .ok, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: data)))
  }

  private func finish(
    _ result: GuidedChat.Result,
    timings: GenerationTimings,
    includeUsage: Bool,
    sink: AsyncStream<String>.Continuation
  ) {
    if let call = result.call {
      sink.yield(
        sseToolCallChunk(
          modelId: model,
          index: 0,
          name: call.function.name,
          arguments: call.function.arguments))
    }
    sink.yield(
      sseChunk(
        modelId: model,
        reasoningContent: nil,
        content: nil,
        finishReason: result.reason,
        timings: timings))
    if includeUsage {
      sink.yield(
        sseUsageChunk(
          modelId: model,
          promptTokens: promptCount,
          completionTokens: result.count,
          timings: timings))
    }
  }

  func streaming(includeUsage: Bool) -> Response {
    log.debug("guided.stream_started")
    let (stream, sink) = AsyncStream<String>.makeStream()
    sink.yield(": connected\r\n\r\n")
    slot.prefill.begin(sink, model: model, total: promptCount)
    let heartbeat = startSSEKeepalive(sink)
    let task = Task {
      defer {
        heartbeat.cancel()
        slot.prefill.detach()
        preparation?.release()
        slot.release()
        sink.finish()
      }
      do {
        let result = try await generation.generate(
          input: input,
          container: container,
          prefill: prefill,
          firstEmission: firstEmission,
          beforeNextToken: slot.permit?.beforeNextToken()
        ) { delta in
          slot.prefill.finish()
          sink.yield(
            sseChunk(modelId: model, reasoningContent: nil, content: delta, finishReason: nil))
        }
        let timings = slot.timings(prompt: promptCount, generated: result.count)
        let duration = Date().timeIntervalSince(started)
        slot.prefill.finish()
        finish(result, timings: timings, includeUsage: includeUsage, sink: sink)
        await slot.finishStats(fallback: stats, tokens: result.count, duration: duration)
      } catch {
        await slot.finishStats(
          fallback: stats, tokens: 0, duration: Date().timeIntervalSince(started))
        if Task.isCancelled { return }
        sink.yield("data: \(errorJSON(error))\r\n\r\n")
      }
      sink.yield("data: [DONE]\r\n\r\n")
    }
    ClientStreamMonitor.register(task)
    sink.onTermination = { @Sendable _ in task.cancel() }
    return Response(
      status: .ok,
      headers: sseHeaders(),
      body: .init(asyncSequence: stream.map { ByteBuffer(string: $0) }))
  }
}
