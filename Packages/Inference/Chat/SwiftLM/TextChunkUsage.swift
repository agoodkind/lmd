//
//  TextChunkUsage.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import DFlash
import MLXLMCommon
import os

private let log = AppLogger.logger(category: "TextChunkUsage")

/// The producer can decode ahead of the HTTP consumer. Pair each text fragment
/// with the token counts it had when the decoder emitted it.
final class TextChunkUsage: Sendable {
  struct Drafts: Sendable {
    let proposed: Int
    let accepted: Int
  }

  struct Counts: Sendable {
    let generated: Int
    let reasoning: Int
    let drafts: Drafts?
    let dflash: DFlashUsage?
    let logprobs: [LogprobEntry]?
  }

  private struct Round {
    let totals: SpeculativeDecodingTelemetry
    let acceptedBefore: Int

    func drafts(through generated: Int) -> Drafts {
      // Each round emits accepted drafts before the target's correction or bonus.
      let emitted = max(0, generated - totals.emittedTokenCount)
      let accepted = min(totals.acceptedDraftTokenCount, acceptedBefore + emitted)
      return Drafts(proposed: totals.draftTokenCount, accepted: accepted)
    }
  }

  private struct State {
    var pending = ArraySlice<Counts>()
    var first: (elapsed: Duration, generated: Int)?
    var verified: Round?
    var consumed: Drafts?
    var reports = ArraySlice<DFlashUsage>()
    var consumedDFlash: DFlashUsage?
    var logprobs: [LogprobEntry]?
  }

  let started = ContinuousClock.now
  private let state = OSAllocatedUnfairLock(initialState: State())

  var firstEmission: (elapsed: Duration, generated: Int)? { state.withLock { $0.first } }

  func drafts(generated: Int, finished: Bool) -> Drafts? {
    state.withLock { counters in
      finished ? counters.verified?.drafts(through: generated) : counters.consumed
    }
  }

  // The producer reports each cycle before it emits tokens. The final report
  // updates elapsed time for the last cycle.
  func reportDFlash(_ usage: DFlashUsage) {
    state.withLock { counters in
      if counters.reports.last?.verifyCycles == usage.verifyCycles { counters.reports.removeLast() }
      counters.reports.append(usage)
    }
  }

  func advanceDFlash(to cycle: Int) {
    state.withLock { counters in
      while let report = counters.reports.first, report.verifyCycles < cycle {
        counters.reports.removeFirst()
      }
    }
  }

  func dflash(generated: Int, finished: Bool) -> DFlashUsage? {
    state.withLock { counters in
      let report = finished ? counters.reports.first : counters.consumedDFlash
      return report?.through(generated: generated)
    }
  }

  func emitted(generated: Int) {
    state.withLock { counters in
      if counters.first == nil { counters.first = (started.duration(to: .now), generated) }
    }
  }

  func observer(
    reasoning: ReasoningTokenCounter? = nil, logprobTokenizer: (any Tokenizer)? = nil
  ) -> TextTokenProgress {
    var progress = TextTokenProgress(reasoning: reasoning) { [self] generated, reasoning in
      state.withLock { counters in
        if counters.first == nil { counters.first = (started.duration(to: .now), generated) }
        let drafts = counters.verified?.drafts(through: generated)
        counters.pending.append(
          Counts(
            generated: generated,
            reasoning: reasoning,
            drafts: drafts,
            dflash: counters.reports.first,
            logprobs: counters.logprobs))
        // The decoder can buffer several byte tokens or emit several fragments for one token.
        counters.logprobs?.removeAll()
      }
    }
    if let logprobTokenizer {
      state.withLock { $0.logprobs = [] }
      progress.didSampleLogProbabilities = { [self] probabilities in
        let entry = LogprobEntry(probabilities, tokenizer: logprobTokenizer)
        state.withLock { $0.logprobs?.append(entry) }
      }
    }
    progress.didVerifyMTPRound = { [self] telemetry in
      state.withLock { counters in
        let previous = counters.verified?.totals.acceptedDraftTokenCount ?? 0
        counters.verified = Round(totals: telemetry, acceptedBefore: previous)
      }
    }
    return progress
  }

  func next() -> Counts? {
    state.withLock { counters in
      let counts = counters.pending.popFirst()
      counters.consumed = counts?.drafts
      counters.consumedDFlash = counts?.dflash
      return counts
    }
  }
}

// MARK: - VisibleLogprobs

/// A decoder can buffer several tokens before emitting text. HTTP can then
/// withhold a possible stop sequence or strip framing from that text.
struct VisibleLogprobs {
  private var pending = ArraySlice<LogprobEntry>()
  private var matchedBytes = 0
  private var afterFrame = false
  private var thinking: Bool

  init(startInThinking: Bool = false) {
    thinking = startInThinking
  }

  mutating func endFrame() {
    afterFrame = true
  }

  mutating func append(_ entries: [LogprobEntry], text: String) {
    defer { afterFrame = false }
    guard afterFrame else {
      pending.append(contentsOf: entries)
      return
    }
    // A tool call does not publish a text count. Its tokens can precede
    // the first visible text in the next count.
    var start = entries.endIndex
    var remaining = text.utf8.count
    while start > 0, remaining > 0 {
      start -= 1
      remaining -= entries[start].bytes.count
    }
    pending.append(contentsOf: entries[start...])
  }

  private static let delimiters =
    (ThinkingStateTracker.openTags + ThinkingStateTracker.closeTags
    + ["thought\n"]).map { Array($0.utf8) }

  private mutating func removeDelimiter(before visible: Substring.UTF8View) -> Bool {
    guard matchedBytes == 0, let first = pending.first?.bytes.first,
      first == UInt8(ascii: "<") || first == UInt8(ascii: "t")
    else { return false }
    for delimiter in Self.delimiters
    where delimiter.first == first && !visible.starts(with: delimiter) {
      var remainder = delimiter[...]
      var count = 0
      for entry in pending {
        guard remainder.starts(with: entry.bytes) else { break }
        count += 1
        remainder = remainder.dropFirst(entry.bytes.count)
        if remainder.isEmpty {
          thinking = !ThinkingStateTracker.closeTags.contains { $0.utf8.elementsEqual(delimiter) }
          pending.removeFirst(count)
          return true
        }
      }
    }
    return false
  }

  // A response can contain answer text both before and after an inline thinking block.
  // Match each channel separately while consuming tokens in generation order.
  mutating func take(_ text: String, reasoning: String = "") -> [LogprobEntry] {
    guard !pending.isEmpty else { return [] }
    var answer = text.utf8[...]
    var thought = reasoning.utf8[...]
    var result = [LogprobEntry]()
    while var entry = pending.first, !answer.isEmpty || !thought.isEmpty {
      let useThought = !thought.isEmpty && (thinking || answer.isEmpty)
      let visible = useThought ? thought : answer
      if removeDelimiter(before: visible) { continue }
      if matchedBytes == 0 { entry.alignLeadingSpace(with: visible) }
      let bytes = entry.bytes.dropFirst(matchedBytes)
      if !bytes.isEmpty, visible.starts(with: bytes) {
        result.append(entry)
        if useThought {
          thought = thought.dropFirst(bytes.count)
        } else {
          answer = answer.dropFirst(bytes.count)
        }
      } else if bytes.starts(with: visible) {
        // Only report a token after the client receives all of its bytes.
        pending[pending.startIndex] = entry
        matchedBytes += visible.count
        break
      }
      matchedBytes = 0
      pending.removeFirst()
    }
    return result
  }
}
