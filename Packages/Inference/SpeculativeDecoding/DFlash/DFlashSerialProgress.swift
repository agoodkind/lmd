//
//  DFlashSerialProgress.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "DFlashSerialProgress")

struct DFlashSerialProgress {
  private static let nanosPerMillisecond = 1_000_000.0
  private static let nanosPerMicrosecond = 1_000.0

  let start: UInt64
  let report: ((DFlashUsage) -> Void)?
  var prefillNs = 0
  var replayNs = 0
  var cycles = 0
  private(set) var accepted = 0
  private var acceptedStop = false

  init(start: UInt64, report: ((DFlashUsage) -> Void)?) {
    self.start = start
    self.report = report
  }

  // DFlash includes the terminal token in its summary. HTTP usage counts visible drafts.
  mutating func record(accepted count: Int, endsOnStop: Bool) {
    accepted += count
    acceptedStop = endsOnStop && count > 0
  }

  func publish(_ draft: DFlashSerialDraft, elapsedNs: UInt64? = nil) {
    guard let report else { return }
    let elapsed = elapsedNs ?? (DispatchTime.now().uptimeNanoseconds - start)
    report(
      DFlashUsage(
        proposedTokens: draft.proposed,
        acceptedTokens: acceptedStop ? accepted - 1 : accepted,
        verifyCycles: cycles,
        draftMs: Double(draft.draftNs) / Self.nanosPerMillisecond,
        replayMs: Double(replayNs) / Self.nanosPerMillisecond,
        verifyMs: Double(draft.verifyNs) / Self.nanosPerMillisecond,
        elapsedMs: Double(elapsed) / Self.nanosPerMillisecond
      )
    )
  }

  func summary(
    _ draft: DFlashSerialDraft,
    promptCount: Int,
    generated: [Int]
  ) -> DFlashSummary {
    let elapsed = DispatchTime.now().uptimeNanoseconds - start
    publish(draft, elapsedNs: elapsed)
    let ratio = generated.isEmpty ? 0 : Double(accepted) / Double(generated.count)
    return DFlashSummary(
      elapsedUs: Double(elapsed) / Self.nanosPerMicrosecond,
      promptTokenCount: promptCount,
      generatedTokenIDs: generated,
      proposedTokens: draft.proposed,
      acceptedFromDraft: accepted,
      acceptanceRatio: ratio,
      blockTokens: draft.maximum,
      cyclesCompleted: cycles,
      phaseTimingsUs: .init(
        prefill: Double(prefillNs) / Self.nanosPerMicrosecond,
        draft: Double(draft.draftNs) / Self.nanosPerMicrosecond,
        verify: Double(draft.verifyNs) / Self.nanosPerMicrosecond,
        replay: Double(replayNs) / Self.nanosPerMicrosecond
      )
    )
  }
}
