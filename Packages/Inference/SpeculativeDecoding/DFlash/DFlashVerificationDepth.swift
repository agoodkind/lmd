//
//  DFlashVerificationDepth.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger

private let log = AppLogger.logger(category: "DFlashVerificationDepth")

/// Estimates the time per committed token for one serial DFlash request.
/// Each block includes an anchor. Proposal and acceptance counts exclude it.
struct DFlashVerificationDepth {
  private static let sampledWindow = 5
  private static let greedyWindow = 3
  private static let minimumWidth = 2
  private static let probeInterval = 4

  private struct Cycle {
    let committed: Int
    let duration: Double
  }

  private struct Measurement {
    let width: Int
    let committed: Int
    let cost: Double
    let deviation: Double

    private static let halves = 2
    private static let secondLast = 2
    private static let deviations = 3.0

    init(width: Int, cycles: [Cycle]) {
      let middle = cycles.count / Self.halves
      let times = cycles.map(\.duration).sorted()
      let median = times[middle]
      let spread = times.map { abs($0 - median) }.sorted()[middle]
      // Cap only an isolated slow cycle. Every committed token counts, including
      // long runs of accepted proposals in an otherwise low-acceptance window.
      let ceiling = max(times[times.count - Self.secondLast], median + Self.deviations * spread)
      let elapsed = times.reduce(0.0) { $0 + min($1, ceiling) }
      let tokens = cycles.reduce(0.0) { $0 + Double($1.committed) }
      self.width = width
      committed = cycles.map(\.committed).sorted()[middle]
      cost = elapsed / tokens
      deviation = spread * Double(cycles.count) / tokens
    }

    func improves(on previous: Measurement) -> Bool {
      // Keep the current width when normal timing variation covers the difference.
      if cost + deviation < previous.cost - previous.deviation { return true }
      // At equal cost, omit rows that the target consistently rejects.
      return width < previous.width && previous.committed <= width
        && committed >= previous.committed && cost == previous.cost
    }
  }

  private let maximum: Int
  private let window: Int
  private var width: Int
  private var cycles: [Cycle] = []
  private var baseline: Measurement?
  private var previousCommitted: Int?
  private var windowsSinceProbe = 0

  init(maximum: Int, sampled: Bool) {
    precondition(maximum > 0, "DFlash needs at least one anchor.")
    self.maximum = maximum
    self.width = maximum
    // Sampling adds variation to both acceptance and target draw time.
    self.window = sampled ? Self.sampledWindow : Self.greedyWindow
  }

  func blockLength(remaining: Int) -> Int {
    min(width, max(0, remaining))
  }

  mutating func record(
    proposed: Int, accepted: Int, draftNs: Int, verifyNs: Int, replayNs: Int
  ) {
    // An output limit can shorten a block. It gives no evidence about the intended width.
    guard maximum > Self.minimumWidth, proposed == width - 1, (0...proposed).contains(accepted),
      draftNs >= 0, verifyNs >= 0, replayNs >= 0
    else { return }
    let duration = Double(draftNs) + Double(verifyNs) + Double(replayNs)
    guard duration > 0 else { return }
    let committed = accepted + 1
    cycles.append(Cycle(committed: committed, duration: duration))
    guard cycles.count == window else { return }

    let measured = Measurement(width: width, cycles: cycles)
    cycles.removeAll(keepingCapacity: true)
    if let baseline {
      let winner = measured.improves(on: baseline) ? measured : baseline
      width = winner.width
      previousCommitted = winner.committed
      self.baseline = nil
      windowsSinceProbe = 0
      return
    }

    // Compare a shorter prefix after persistent rejection. When that prefix fills,
    // try the full block again. Never skip a draft cache update between blocks.
    let filled = measured.committed == width
    let changed = previousCommitted.map { ($0 == width) != filled } ?? true
    previousCommitted = measured.committed
    windowsSinceProbe += 1
    let probeDue = windowsSinceProbe >= Self.probeInterval
    guard changed || probeDue else { return }

    // Even a two-row block that keeps rejecting its proposal can become slower.
    let shorter = max(Self.minimumWidth, measured.committed)
    let candidate = filled || (probeDue && shorter == width) ? maximum : shorter
    guard candidate != width else { return }
    baseline = measured
    width = candidate
  }
}
