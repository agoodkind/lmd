//
//  DFlashBatcher.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashBatcher")

// MARK: - DFlashBatchTargetModel

/// The target updates each row's caches at its own position and supports independent rollback.
public protocol DFlashBatchTargetModel: DFlashTargetModel {
  func forwardBatchWithCapture(
    _ inputs: MLXArray, caches: [[KVCache]], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray])
}

// MARK: - DFlashBatcher

public actor DFlashBatcher {
  private let target: any DFlashBatchTargetModel
  private let draft: DFlashDraftModel
  private let backend = DFlashDraftBackend()
  private let captures: Set<Int>
  private let width: Int
  private let prefillSize: Int
  private let candidateTrees: Bool
  private let afterStep: @Sendable (Int) async -> Void
  private let signal = BatchSignal()
  private var rows: [Row] = []
  private var running = false
  public private(set) var peakBatchSize = 0

  @preconcurrency
  public init(
    targetModel: any DFlashBatchTargetModel,
    draftModel: DFlashDraftModel,
    blockTokens: Int? = nil,
    prefillSize: Int = 2_048,
    candidateTrees: Bool = false,
    afterStep: @escaping @Sendable (Int) async -> Void = { _ in await Task.yield() }
  ) {
    target = targetModel
    draft = draftModel
    captures = Set(draftModel.targetLayerIDs.map { $0 + 1 })
    width = max(1, min(blockTokens ?? draftModel.blockSize, draftModel.blockSize))
    self.prefillSize = max(1, prefillSize)
    self.candidateTrees = candidateTrees && draftModel.selector != nil
    self.afterStep = afterStep
  }

  public enum InputError: Error {
    case invalidToken
    case invalidPrefix
    case invalidCaptureLayer
    case requiresDFlash2
    case emptyVocabulary
  }

  @preconcurrency
  public func generate(
    promptTokens: [Int],
    maxNewTokens: Int,
    stopTokenIDs: [Int] = [],
    suppressTokenIDs: [Int]? = nil,
    parameters: GenerateParameters? = nil,
    prefix: DFlashPrefix? = nil,
    permit: BatchPermit? = nil,
    reportUsage: (@Sendable (DFlashUsage) -> Void)? = nil
  ) async throws -> AsyncStream<DFlashEvent> {
    try Task.checkCancellation()
    try target.dflashCheckTargetStorage()
    try validatePrefix(prefix, promptCount: promptTokens.count)
    let (stream, output) = AsyncStream<DFlashEvent>.makeStream()
    guard !promptTokens.isEmpty, maxNewTokens > 0 else {
      await prefix?.reply?.finish(cache: [], generated: [])
      output.finish()
      return stream
    }
    guard maxNewTokens <= Int(Int32.max) - promptTokens.count,
      promptTokens.allSatisfy({ (0..<draft.args.vocabularySize).contains($0) })
    else { throw InputError.invalidToken }
    let mask = DFlashRuntime.buildSuppressTokenMask(
      vocabSize: draft.args.vocabularySize, suppressTokenIDs: suppressTokenIDs)
    if let mask, mask.all().item(Bool.self) { throw InputError.emptyVocabulary }
    let targetCache = try DFlashRuntime.makeTargetCache(
      targetModel: target, recurrentState: parameters?.recurrentState ?? .fp32)
    guard captures.allSatisfy(targetCache.indices.contains) else {
      throw InputError.invalidCaptureLayer
    }
    let row = Row(
      prompt: promptTokens,
      limit: maxNewTokens,
      stops: Set(stopTokenIDs),
      parameters: parameters,
      mask: mask,
      targetCache: targetCache,
      draftCache: backend.makeCache(draftModel: draft),
      output: output,
      reportUsage: reportUsage,
      permit: permit,
      signal: signal)
    // Only admit a row after its private target state and features agree.
    if let prefix { try await row.restore(prefix) }
    try Task.checkCancellation()
    // No operation after binding can throw and leave a recorder waiting for admission.
    if let prefix, let reply = prefix.reply {
      row.bind(reply, start: prefix.boundary)
    }
    output.onTermination = { [weak row] reason in
      if case .cancelled = reason { row?.cancel() }
    }
    rows.append(row)
    let rowCount = rows.count
    log.debug("batch.admitted rows=\(rowCount, privacy: .public)")
    signal.wake()
    if !running {
      running = true
      Task { await self.run() }
    }
    return stream
  }

  private func validatePrefix(_ prefix: DFlashPrefix?, promptCount: Int) throws {
    guard draft.args.isDFlash2 else { throw InputError.requiresDFlash2 }
    if let prefix {
      guard prefix.boundary > 0, prefix.boundary < promptCount,
        prefix.featureWidth > 0, prefix.featureWidth == draft.captureWidth,
        (prefix.reply?.pageSize ?? 1) > 0
      else { throw InputError.invalidPrefix }
    }
  }

  private func run() async {
    while !rows.isEmpty {
      let permits = rows.compactMap { $0.cancelled ? nil : $0.permit }
      let parked = await BatchPermit.suspendedIDs(permits, signal: signal)
      let selected = rows.filter { $0.permit?.isSuspended(in: parked) != true || $0.cancelled }
      if selected.isEmpty {
        await signal.wait()
        continue
      }
      await prefill(selected)
      let ready = selected.filter { !$0.cancelled && !$0.finished && $0.promptRemaining == 0 }
      // Every target cache grows by the verification width before rollback.
      // A shorter row must never allocate its neighbor's extra positions.
      let rounds = Dictionary(grouping: ready) { row in
        candidateTrees ? row.treeWidth(maximum: width) : min(width, row.verificationWidth)
      }
      for (block, group) in rounds {
        if candidateTrees {
          for start in stride(from: 0, to: group.count, by: Self.treeRowLimit) {
            let batch = Array(group[start..<min(group.count, start + Self.treeRowLimit)])
            verifyTrees(batch, block: block)
            peakBatchSize = max(peakBatchSize, batch.count)
          }
        } else {
          verify(group, block: block)
          peakBatchSize = max(peakBatchSize, group.count)
        }
      }
      await closeCompletedRows()
      await afterStep(ready.count)
    }
    running = false
  }

  private func prefill(_ selected: [Row]) async {
    let pending = selected.filter { !$0.cancelled && $0.promptRemaining > 0 }
    // Equal chunk sizes share a forward pass without adding tokens to recurrent state.
    let groups = Dictionary(grouping: pending) { $0.nextPromptSize(limit: prefillSize) }
    for (size, candidates) in groups {
      let group = candidates.filter { !$0.cancelled }
      guard !group.isEmpty else { continue }
      let ids = concatenated(group.map { $0.nextPrompt(size) }, axis: 0)
      guard let (logits, hidden) = checkedForward(group, ids: ids) else { continue }
      for (index, row) in group.enumerated() {
        row.prefill(
          last: logits[index, -1, 0...], hidden: hidden[index..<(index + 1)], width: width)
      }
      // The scheduler remains the only writer while the snapshot uses the live caches.
      for row in group where row.atBoundary { await row.savePrefix() }
    }
  }

  private func closeCompletedRows() async {
    // Remove exactly the rows we finalize. Another request may arrive or cancel during finish.
    var closing = [Row]()
    rows.removeAll { row in
      guard row.cancelled || row.finished else { return false }
      closing.append(row)
      return true
    }
    let tails = closing.filter(\.needsFinalAnchor)
    if !tails.isEmpty {
      let ids = concatenated(tails.map(\.anchor), axis: 0).reshaped(tails.count, 1)
      if let (_, features) = checkedForward(tails, ids: ids) {
        eval(features, tails.flatMap(\.targetCache))
        for (index, row) in tails.enumerated() {
          row.recordFinalAnchor(features[index..<(index + 1)])
        }
      }
    }
    for row in closing { await row.close() }
  }

  private func checkedForward(_ group: [Row], ids: MLXArray) -> (MLXArray, MLXArray)? {
    do {
      try target.dflashCheckTargetStorage()
      let (logits, features) = target.forwardBatchWithCapture(
        ids, caches: group.map(\.targetCache), captureLayerIDs: captures)
      try target.dflashCheckTargetStorage()
      return (
        logits,
        extractContextFeatureFromDict(
          capturedDict: features, targetLayerIDs: draft.targetLayerIDs)
      )
    } catch {
      for row in group { row.failTargetRead() }
      return nil
    }
  }

  // Each pass visits at most one position per request. Rejected alternatives never fetch experts.
  static let treeRowLimit = 32
  private static let nodesPerProposal = 2

  static func treeBudget(block: Int) -> Int {
    min(DFlashCandidateTree.maximumNodes, nodesPerProposal * max(0, block - 1))
  }

  final class TreePath {
    let row: Row
    let tree: DFlashCandidateTree
    let draftTime: UInt64
    let depth: Int
    let start = DispatchTime.now().uptimeNanoseconds
    var input: Int
    var parent: Int?
    var tokens = [Int]()
    var captures = [MLXArray]()

    init(row: Row, tree: DFlashCandidateTree, draftTime: UInt64, block: Int) {
      self.row = row
      self.tree = tree
      self.draftTime = draftTime
      depth = block - 1
      input = row.anchor.item(Int.self)
    }
  }

  private func verifyTrees(_ group: [Row], block: Int) {
    let start = DispatchTime.now().uptimeNanoseconds
    let trees: [DFlashCandidateTree]
    if block > 1, let selector = draft.selector {
      let (hidden, logits) = backend.batchCandidates(
        targetModel: target,
        draftModel: draft,
        input: .init(
          caches: group.map(\.draftCache),
          anchors: concatenated(group.map(\.anchor)),
          hidden: group.map(\.features),
          blockLen: block))
      trees = group.indices.map { index in
        let row = group[index]
        return selector.tree(
          hidden: hidden[index..<(index + 1)],
          logits: logits[index..<(index + 1)],
          anchor: row.anchor,
          suppress: row.mask,
          nodeBudget: Self.treeBudget(block: block))
      }
    } else {
      trees = Array(repeating: DFlashCandidateTree(), count: group.count)
    }
    let draftTime = block > 1 ? DispatchTime.now().uptimeNanoseconds - start : 0
    var paths = zip(group, trees).map { row, tree in
      TreePath(row: row, tree: tree, draftTime: draftTime, block: block)
    }
    while !paths.isEmpty {
      paths.removeAll { $0.row.cancelled }
      guard !paths.isEmpty else { break }
      let ids = MLXArray(paths.map { UInt32($0.input) }, [paths.count, 1])
      guard let (logits, hidden) = checkedForward(paths.map(\.row), ids: ids) else { return }
      eval(logits, hidden)
      paths = paths.enumerated().compactMap { index, path in
        let range = index..<(index + 1)
        let more = path.row.advanceTree(
          path, logits: logits[range, 0, 0...], hidden: hidden[range], width: width)
        return more ? path : nil
      }
    }
  }

  private func verify(_ group: [Row], block: Int) {
    let anchors = concatenated(group.map(\.anchor), axis: 0)
    let ids: MLXArray
    if block == 1 {
      ids = anchors.reshaped(group.count, 1)
    } else {
      let start = DispatchTime.now().uptimeNanoseconds
      var suppress: MLXArray?
      if group.contains(where: { $0.mask != nil }) {
        let allAllowed = MLXArray.zeros([draft.args.vocabularySize], dtype: .bool)
        suppress = stacked(group.map { $0.mask ?? allAllowed }).expandedDimensions(axis: 1)
      }
      let proposals = backend.draftBatch(
        targetModel: target,
        draftModel: draft,
        input: .init(
          caches: group.map(\.draftCache),
          anchors: anchors,
          hidden: group.map(\.features),
          blockLen: block),
        suppress: suppress)
      ids = concatenated([anchors.reshaped(group.count, 1), proposals], axis: 1)
      eval(ids)
      let duration = DispatchTime.now().uptimeNanoseconds - start
      for row in group { row.draftNs += duration }
    }
    for row in group {
      DFlashRuntime.armTargetRollback(targetCache: row.targetCache, prefixLen: row.position)
    }
    let start = DispatchTime.now().uptimeNanoseconds
    guard let (logits, hidden) = checkedForward(group, ids: ids) else { return }
    eval(logits, hidden)
    let elapsed = DispatchTime.now().uptimeNanoseconds - start
    for (index, row) in group.enumerated() {
      row.commit(
        ids: ids[index],
        logits: logits[index..<(index + 1)],
        hidden: hidden[index..<(index + 1)],
        verificationNs: elapsed,
        width: width)
    }
  }
}
