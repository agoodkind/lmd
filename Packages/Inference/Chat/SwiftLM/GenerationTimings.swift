//
//  GenerationTimings.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import MLXLMCommon

private let log = AppLogger.logger(category: "GenerationTimings")

struct GenerationTimings: Encodable, Sendable {
  private static let millisecondsPerSecond = 1_000.0
  private static let attosecondsPerMillisecond = 1e15
  let fields: [String: JSONValue]
  let dflash: DFlashUsage?

  init(
    prompt: Int,
    cached: Int,
    generated: Int,
    elapsed: Duration,
    first: (
      elapsed: Duration,
      generated: Int
    )?,
    proposed: Int? = nil,
    accepted: Int? = nil,
    skipped: Int = 0,
    active: ActiveAttentionMetrics? = nil,
    dflash: DFlashUsage? = nil
  ) {
    self.dflash = dflash
    func milliseconds(_ duration: Duration) -> Double {
      let parts = duration.components
      return Double(parts.seconds) * Self.millisecondsPerSecond + Double(parts.attoseconds)
        / Self.attosecondsPerMillisecond
    }
    let prefill = first?.elapsed ?? elapsed
    let promptMs = milliseconds(prefill)
    let decodeMs = milliseconds(elapsed - prefill)
    let decoded = max(0, generated - (first?.generated ?? generated))
    var values: [String: JSONValue] = [
      "prompt_n": .int(prompt),
      "cache_n": .int(cached),
      "prompt_ms": .double(promptMs),
      "prompt_per_second": .double(
        promptMs > 0 ? Double(max(0, prompt - cached)) * Self.millisecondsPerSecond / promptMs : 0),
      "predicted_n": .int(generated),
      "predicted_ms": .double(decodeMs),
      "predicted_per_second": .double(
        decodeMs > 0 ? Double(decoded) * Self.millisecondsPerSecond / decodeMs : 0),
    ]
    if let active {
      values["active_kv_read_bytes"] = .int(Int(active.bytesRead))
      values["active_kv_write_bytes"] = .int(Int(active.bytesWritten))
      values["active_kv_peak_bytes"] = .int(Int(active.peakStoredBytes))
      values["active_kv_staging_peak_bytes"] = .int(Int(active.peakStagingBytes))
    }
    if skipped > 0 {
      values["specprefill_skipped_n"] = .int(skipped)
    }
    if let proposed, proposed > 0, let accepted {
      values["draft_n"] = .int(proposed)
      values["draft_n_accepted"] = .int(accepted)
    }
    fields = values
  }

  func encode(to encoder: Encoder) throws {
    try fields.encode(to: encoder)
  }
}

// MARK: - GenerationSlot

extension GenerationSlot {
  func finalTimings(prompt: Int, generated: Int, info: GenerateCompletionInfo? = nil) async
    -> GenerationTimings
  {
    // Existing timings exclude prompt snapshot writes. Disk readers must finish before we count their bytes.
    let measured =
      activeAttention == nil ? timings(prompt: prompt, generated: generated, info: info) : nil
    await finishReply()
    return measured ?? timings(prompt: prompt, generated: generated, info: info)
  }

  func timings(prompt: Int, generated: Int, info: GenerateCompletionInfo? = nil)
    -> GenerationTimings
  {
    let first = textCounts.firstEmission
    let draft = textCounts.dflash(generated: generated, finished: info != nil)
    // Client stops use the last consumed fragment. Final usage excludes the model's stop token.
    let mtp = textCounts.drafts(generated: generated, finished: info != nil)
    let telemetry = info?.speculativeDecodingTelemetry
    return GenerationTimings(
      prompt: prompt,
      cached: cachedPromptTokens,
      generated: generated,
      elapsed: textCounts.started.duration(to: .now),
      first: first,
      proposed: draft?.proposedTokens ?? mtp?.proposed ?? info?.proposedDraftTokens
        ?? telemetry?.draftTokenCount,
      accepted: draft?.acceptedTokens ?? mtp?.accepted ?? info?.acceptedDraftTokens
        ?? telemetry?.acceptedDraftTokenCount,
      skipped: prefill.skippedTokens,
      active: activeAttention?.store.metrics(),
      dflash: draft)
  }
}
