//
//  DFlashBatcher+Row.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashBatcherRow")

extension DFlashBatcher {
  // The actor owns every array and cache. Only cancellation crosses executor boundaries.
  final class Row: @unchecked Sendable {
    private static let featureRank = 3
    private static let widthAxis = 2
    private static let nanosPerMicrosecond = 1_000.0
    private static let nanosPerMillisecond = 1_000_000.0

    let permit: BatchPermit?
    private let signal: BatchSignal
    let targetCache: [KVCache]
    let draftCache: [ContextOnlyDraftKVCache]
    private let prompt: MLXArray
    private let limit: Int
    private let stops: Set<Int>
    var mask: MLXArray? { sampling.mask }
    private let output: AsyncStream<DFlashEvent>.Continuation
    private let reportUsage: (@Sendable (DFlashUsage) -> Void)?
    private let lock = NSLock()
    private let started = DispatchTime.now().uptimeNanoseconds
    private var cancellationRequested = false
    private var saving: Task<Void, Never>?
    private var prefix: DFlashPrefix?
    private var reply: (recorder: any DFlashReplyRecorder, start: Int)?
    private var sampling: DFlashSampling
    private var generated = [Int]()
    private var chunks = [MLXArray]()
    private var proposed = 0
    private var accepted = 0
    private var cycles = 0
    private var candidateCount: Int?
    private var treeDepth: DFlashVerificationDepth?
    private var prefillNs: UInt64 = 0
    private var verifyNs: UInt64 = 0
    private var replayNs = 0
    var draftNs: UInt64 = 0
    private(set) var position = 0
    private var summary: DFlashSummary?
    private var terminalToken: Int?
    private var targetReadFailed = false
    var finished: Bool { summary != nil || targetReadFailed }
    private(set) var anchor = MLXArray.zeros([0], dtype: .uint32)
    private(set) var features = MLXArray.zeros([0])

    var cancelled: Bool { lock.withLock { cancellationRequested } }
    var promptRemaining: Int { max(0, prompt.size - position) }
    var remaining: Int { limit - generated.count }
    // The initial token counts against the first block. Later anchors already appeared in the prior cycle.
    var verificationWidth: Int { cycles == 0 ? remaining : remaining + 1 }
    private var acceptance: Double { proposed == 0 ? 0 : Double(accepted) / Double(proposed) }

    init(
      prompt ids: [Int],
      limit: Int,
      stops: Set<Int>,
      parameters: GenerateParameters?,
      mask: MLXArray?,
      targetCache: [KVCache],
      draftCache: [ContextOnlyDraftKVCache],
      output: AsyncStream<DFlashEvent>.Continuation,
      reportUsage: (@Sendable (DFlashUsage) -> Void)?,
      permit: BatchPermit?,
      signal: BatchSignal
    ) {
      self.permit = permit
      self.signal = signal
      prompt = MLXArray(ids.map(UInt32.init), [1, ids.count])
      sampling = DFlashSampling(parameters: parameters, prompt: prompt, mask: mask)
      self.limit = limit
      self.stops = stops
      self.targetCache = targetCache
      self.draftCache = draftCache
      self.output = output
      self.reportUsage = reportUsage
    }

    func bind(_ recorder: any DFlashReplyRecorder, start: Int) {
      reply = (recorder, start)
      recorder.bindCancel { [weak self] in self?.cancel() }
    }

    func cancel() {
      let task = lock.withLock {
        cancellationRequested = true
        return saving
      }
      task?.cancel()
      signal.wake()
    }

    func restore(_ prefix: DFlashPrefix) async throws {
      let restored = await prefix.restore(targetCache)
      try Task.checkCancellation()
      if let restored {
        guard restored.ndim == Self.featureRank, restored.dim(0) == 1,
          restored.dim(1) > 0, restored.dim(1) <= prefix.boundary,
          restored.dim(Self.widthAxis) == prefix.featureWidth,
          [DType.float16, .bfloat16, .float32].contains(restored.dtype)
        else { throw InputError.invalidPrefix }
        position = restored.dim(1)
        chunks = [restored]
      }
      guard offsetsMatch() else { throw InputError.invalidPrefix }
      if position < prefix.boundary { self.prefix = prefix }
    }

    private func offsetsMatch() -> Bool {
      for layer in targetCache {
        guard layer.offset == position else { return false }
        if let list = layer as? CacheList {
          var valid = true
          list.mapChildren { child in
            if child.offset != position { valid = false }
            return child
          }
          if !valid { return false }
        }
      }
      return true
    }

    func nextPromptSize(limit: Int) -> Int {
      min(limit, (prefix?.boundary ?? prompt.size) - position)
    }

    var atBoundary: Bool { prefix?.boundary == position }

    func savePrefix() async {
      guard let prefix, atBoundary else { return }
      self.prefix = nil
      guard !cancelled, offsetsMatch() else { return }
      let combined = concatenated(chunks, axis: 1)
      eval(combined, targetCache)
      chunks = [combined]
      // Cancel this row's save without cancelling other requests in the batch.
      let task = lock.withLock { () -> Task<Void, Never>? in
        guard !cancellationRequested else { return nil }
        let work = Task { [self] in
          guard !Task.isCancelled else { return }
          await prefix.save(targetCache, features: combined)
        }
        saving = work
        return work
      }
      await task?.value
      lock.withLock { saving = nil }
    }

    func nextPrompt(_ size: Int) -> MLXArray {
      prompt[0..., position..<(position + size)]
    }

    func prefill(last: MLXArray, hidden: MLXArray, width: Int) {
      eval(hidden)
      chunks.append(hidden)
      position += hidden.dim(1)
      output.yield(.prefillProgress(tokensProcessed: position, tokensTotal: prompt.size))
      guard promptRemaining == 0, !cancelled else { return }
      features = concatenated(chunks, axis: 1)
      chunks.removeAll()
      if let reply {
        let suffix = features[0..., reply.start..., 0...]
        eval(suffix, targetCache)
        // A short pending suffix must not retain the entire prompt feature buffer.
        let tail = MLXArray(data: suffix.asData(access: .noCopyIfContiguous))
        reply.recorder.record(cache: targetCache, features: tail, start: reply.start)
        guard !cancelled else { return }
      }
      anchor = sampling.draw(last.reshaped(1, -1)).reshaped(1)
      eval(features, anchor)
      prefillNs = DispatchTime.now().uptimeNanoseconds - started
      output.yield(
        .prefill(
          promptTokenCount: position, prefillUs: Double(prefillNs) / Self.nanosPerMicrosecond))
      publishUsage()
      emitAnchor(anchor.item(Int.self), width: width)
    }

    func treeWidth(maximum: Int) -> Int {
      if let treeDepth { return treeDepth.blockLength(remaining: verificationWidth) }
      let depth = DFlashVerificationDepth(
        maximum: min(maximum, DFlashCandidateTree.maximumNodes + 1),
        sampled: sampling.sampler != nil)
      treeDepth = depth
      return depth.blockLength(remaining: verificationWidth)
    }

    // Each row records only positions selected by its own target sampler.
    func advanceTree(
      _ path: TreePath, logits: MLXArray, hidden: MLXArray, width: Int
    ) -> Bool {
      guard !cancelled else { return false }
      reply?.recorder.record(cache: targetCache, features: hidden, start: position)
      position += 1
      path.captures.append(hidden)
      let next = sampling.draw(logits).item(Int.self)
      let child = path.tree.child(of: path.parent, token: next)
      if !stops.contains(next), let child {
        path.parent = child
        path.tokens.append(next)
        path.input = next
        return true
      }
      features = concatenated(path.captures, axis: 1)
      eval(features, targetCache)
      guard !cancelled else { return false }
      let duration = DispatchTime.now().uptimeNanoseconds - path.start
      treeDepth?.record(
        proposed: path.depth,
        accepted: path.tokens.count,
        draftNs: Int(path.draftTime),
        verifyNs: Int(duration),
        replayNs: 0)
      draftNs += path.draftTime
      verifyNs += duration
      cycles += 1
      proposed += path.tree.nodes.count
      candidateCount = proposed
      accepted += path.tokens.count
      publishUsage()
      for token in path.tokens { emit(token) }
      emitAnchor(next, width: width)
      return false
    }

    func commit(
      ids: MLXArray, logits: MLXArray, hidden: MLXArray, verificationNs: UInt64, width: Int
    ) {
      let start = DispatchTime.now().uptimeNanoseconds
      let decision = sampling.verify(
        logits: logits, ids: ids, remaining: remaining, stops: stops)
      let proposals = ids[1..<(decision.accepted + 1)].asArray(Int.self)
      let visible = proposals.prefix { !stops.contains($0) }
      // A cancellation during verification leaves only the already emitted anchor to commit.
      let committed = cancelled ? 1 : 1 + visible.count
      let next = decision.next?.item(Int.self)
      verifyNs += verificationNs + (DispatchTime.now().uptimeNanoseconds - start)
      cycles += 1
      accepted += committed - 1
      proposed += ids.size - 1
      // Rollback clears the recurrent tape needed to snapshot a page inside this block.
      features = hidden[0..., ..<committed]
      reply?.recorder.record(cache: targetCache, features: features, start: position)
      position += committed
      let replayStart = DispatchTime.now().uptimeNanoseconds
      DFlashRuntime.restoreTargetCacheAfterAcceptance(
        targetCache,
        targetLen: position,
        acceptanceLength: committed - 1,
        draftedTokens: ids.size - 1)
      eval(features, targetCache)
      if committed < ids.size {
        replayNs += Int(DispatchTime.now().uptimeNanoseconds - replayStart)
      }
      guard !cancelled else {
        // Cancellation can also arrive while recording an already committed page.
        generated.append(contentsOf: visible.prefix(committed - 1))
        return
      }
      publishUsage()
      for id in visible { emit(id) }
      guard !cancelled else { return }
      emitAnchor(proposals.dropFirst(visible.count).first ?? next, width: width)
    }

  }
}

// MARK: - DFlashBatcher.Row

extension DFlashBatcher.Row {
  private func emitAnchor(_ token: Int?, width: Int) {
    guard remaining > 0, let token else {
      finish(width)
      return
    }
    guard !stops.contains(token) else {
      terminalToken = token
      finish(width)
      return
    }
    if !generated.isEmpty { anchor = MLXArray([UInt32(token)]) }
    emit(token)
    if remaining == 0 { finish(width) }
  }

  private func emit(_ token: Int) {
    generated.append(token)
    publish(token)
  }

  private func publish(_ token: Int) {
    output.yield(
      .token(
        tokenID: token,
        generatedTokens: generated.count,
        acceptanceRatio: acceptance,
        cyclesCompleted: cycles))
  }

  private func publishUsage() {
    reportUsage?(
      DFlashUsage(
        proposedTokens: proposed,
        acceptedTokens: accepted,
        verifyCycles: cycles,
        draftMs: Double(draftNs) / Self.nanosPerMillisecond,
        replayMs: Double(replayNs) / Self.nanosPerMillisecond,
        verifyMs: Double(verifyNs) / Self.nanosPerMillisecond,
        elapsedMs: Double(DispatchTime.now().uptimeNanoseconds - started)
          / Self.nanosPerMillisecond,
        candidateNodes: candidateCount))
  }

  var needsFinalAnchor: Bool {
    guard let reply, summary != nil, remaining == 0, !cancelled else { return false }
    let end = prompt.size + generated.count
    return position + 1 == end && end.isMultiple(of: reply.recorder.pageSize)
  }

  func recordFinalAnchor(_ hidden: MLXArray) {
    reply?.recorder.record(cache: targetCache, features: hidden, start: position)
    position += 1
  }

  private func finish(_ width: Int) {
    summary = DFlashSummary(
      elapsedUs: Double(DispatchTime.now().uptimeNanoseconds - started)
        / Self.nanosPerMicrosecond,
      promptTokenCount: prompt.size,
      generatedTokenIDs: generated,
      proposedTokens: proposed,
      acceptedFromDraft: accepted,
      acceptanceRatio: acceptance,
      blockTokens: width,
      cyclesCompleted: cycles,
      phaseTimingsUs: .init(
        prefill: Double(prefillNs) / Self.nanosPerMicrosecond,
        draft: Double(draftNs) / Self.nanosPerMicrosecond,
        verify: Double(verifyNs) / Self.nanosPerMicrosecond,
        replay: Double(replayNs) / Self.nanosPerMicrosecond))
  }

  func failTargetRead() {
    targetReadFailed = true
    summary = nil
  }

  func close() async {
    if targetReadFailed {
      await reply?.recorder.finish(cache: [], generated: [])
      output.finish()
      return
    }
    await reply?.recorder.finish(cache: targetCache, generated: generated)
    if !cancelled, let summary {
      // The handler can close the stream on a stop token. Finish the cache first.
      if let terminalToken { publish(terminalToken) }
      output.yield(.summary(summary))
    }
    output.finish()
  }
}
