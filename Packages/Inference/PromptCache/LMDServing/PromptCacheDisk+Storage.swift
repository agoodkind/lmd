//
//  PromptCacheDisk+Storage.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "PromptCacheDiskStorage")

// MARK: - PromptCacheDisk

extension PromptCacheDisk {
  private func matchingSnapshot(
    _ record: Record, metadata: String, arrays: [String: MLXArray]
  ) -> URL? {
    let key = PromptKey(record)
    guard let url = snapshots.withLock({ $0[key] }) else { return nil }
    do {
      let attributes = try FileManager.default.attributesOfItem(atPath: url.path)
      guard attributes[.type] as? FileAttributeType == .typeRegular,
        let size = attributes[.size] as? NSNumber, size.int64Value <= budget
      else { return nil }
      let data = try Data(contentsOf: url, options: .alwaysMapped)
      guard Self.digest(data) == url.deletingPathExtension().lastPathComponent else { return nil }

      // MLX can serialize tensors in different orders. Compare one lazy tensor at a time.
      var stored: [String: MLXArray]
      let fields: [String: String]
      (stored, fields) = try MLX.loadArraysAndMetadata(data: data)
      guard fields == ["prompt": metadata], stored.count == arrays.count else { return nil }
      for (name, current) in arrays {
        guard let previous = stored.removeValue(forKey: name),
          current.dtype == previous.dtype, current.shape == previous.shape
        else { return nil }
        try checkedEval(current, previous)
        let equal = withExtendedLifetime((current, previous)) {
          current.asData(access: .noCopyIfContiguous).data
            == previous.asData(access: .noCopyIfContiguous).data
        }
        guard equal else { return nil }
      }
      return url
    } catch {
      log.error("cache.compare_failed error=\(error.localizedDescription, privacy: .public)")
      return nil
    }
  }

  public func save(_ state: PromptCacheEntry, cache: [KVCache], replyStart: Int? = nil) {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("PromptCacheDisk.save")
    defer { signposter.endInterval("PromptCacheDisk.save", interval) }
    guard let classes = classes(for: cache) else { return }
    var record = Record(
      fingerprint: fingerprint,
      saltDigest: state.digest,
      tokens: state.tokens,
      classes: classes,
      metadata: state.metaStates,
      checkpoints: state.checkpoints.map(\.position),
      lostPositions: state.lostPositions.isEmpty ? nil : state.lostPositions,
      visionDelta: state.visionDelta,
      replyStart: replyStart)
    if stateFormat == .bf16 { record.stateFormat = .bf16 }
    guard record.acceptsFeatures(state.features),
      record.requiresNativeMTP == (state.nativeMTP != nil),
      record.validRecurrentState(state.states, checkpoints: state.checkpoints)
    else { return }
    guard var arrays = snapshotArrays(state) else { return }
    do {
      if recurrentSnapshot == .int8 {
        record.recurrentLayout = try recurrentSnapshot.encode(
          &arrays, keys: record.recurrentKeys, stateFormat: stateFormat)
      }
      guard arrays.values.reduce(Int64(0), { $0 + Int64($1.nbytes) }) < budget else { return }
      if state.features == nil, state.tokens.count >= PromptCacheBlock.size {
        try split(&arrays, record: &record, cache: cache)
      }
      let encoder = JSONEncoder()
      encoder.outputFormatting = [.sortedKeys]
      let metadata = try encoder.encode(record).base64EncodedString()
      if let existing = matchingSnapshot(record, metadata: metadata, arrays: arrays) {
        promote(existing)
        try trim(prefer: existing)
        return
      }
      try write(arrays, metadata: metadata)
    } catch {
      log.error("cache.write_failed error=\(error.localizedDescription, privacy: .public)")
      cleanup()
    }
  }

  private func snapshotArrays(_ state: PromptCacheEntry) -> [String: MLXArray]? {
    let assistantTensors = 2
    var arrays: [String: MLXArray] = [:]
    arrays["features"] = state.features
    if let mtp = state.nativeMTP {
      guard storesNativeMTP, state.features == nil, mtp.assistant.count == assistantTensors else {
        return nil
      }
      arrays["mtp.hidden"] = mtp.boundaryHidden
      arrays["mtp.keys"] = mtp.assistant[0]
      arrays["mtp.values"] = mtp.assistant[1]
    }
    for (index, layer) in state.states.enumerated() {
      for (part, array) in layer.enumerated() { arrays["\(index).\(part)"] = array }
    }
    for checkpoint in state.checkpoints {
      for (index, layer) in checkpoint.layers {
        for (part, array) in layer.enumerated() {
          arrays["\(checkpoint.position).\(index).\(part)"] = array
        }
      }
    }
    return arrays
  }

  private func write(_ arrays: [String: MLXArray], metadata: String) throws {
    let temporary = directory.appendingPathComponent(".\(UUID()).safetensors")
    defer {
      if FileManager.default.fileExists(atPath: temporary.path) {
        do { try FileManager.default.removeItem(at: temporary) } catch {
          log.error("cache.cleanup_failed error=\(error.localizedDescription, privacy: .public)")
        }
      }
    }
    try MLX.save(arrays: arrays, metadata: ["prompt": metadata], url: temporary)
    let data = try Data(contentsOf: temporary, options: .alwaysMapped)
    guard data.count <= budget else {
      try trim()
      return
    }
    let destination = directory.appendingPathComponent("\(Self.digest(data)).safetensors")
    try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: temporary.path)
    guard rename(temporary.path, destination.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
    log.info("cache.saved bytes=\(data.count, privacy: .public)")
    try trim(prefer: destination)
  }

  private func cleanup() {
    do { try trim() } catch {
      log.error("cache.cleanup_failed error=\(error.localizedDescription, privacy: .public)")
    }
  }

  private struct Candidate {
    let file: File
    let record: Record
    let shared: Int
    let length: Int
  }

  private struct Match {
    let file: File
    let state: PromptCacheEntry
    let shared: Int
    let count: Int
  }

  private func candidates(
    _ lookup: Lookup,
    classes: [String],
    search: inout PromptCacheSearch,
    needsCleanup: inout Bool
  ) throws -> [Candidate] {
    var candidates: [Candidate] = []
    for file in try files() where !file.isBlock && file.bytes <= budget {
      do {
        let record = try header(file.url)
        guard record.fingerprint == fingerprint, record.saltDigest == lookup.digest,
          record.classes == classes
        else { continue }
        var shared = 0
        for (current, saved) in zip(lookup.tokens.prefix(lookup.maximum), record.tokens) {
          guard current == saved else { break }
          shared += 1
        }
        if let start = record.replyStart {
          shared = ReplyCheckpoint.match(shared: shared, promptCount: start)
        }
        guard shared > 0 else { continue }
        search.match(shared, lost: record.lostPositions ?? [])
        let length = record.restorablePrefix(shared)
        if length > lookup.threshold {
          candidates.append(Candidate(file: file, record: record, shared: shared, length: length))
        }
      } catch {
        needsCleanup = true
        discard(file.url, error: error)
        continue
      }
    }
    return candidates.sorted { $0.length > $1.length }
  }

  public func best(
    _ lookup: Lookup,
    cache: [KVCache],
    search: inout PromptCacheSearch,
    score: (PromptCacheEntry, Int) -> Int?
  ) -> (state: PromptCacheEntry, shared: Int)? {
    guard lookup.maximum > lookup.threshold, let classes = classes(for: cache) else { return nil }
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("PromptCacheDisk.best")
    defer { signposter.endInterval("PromptCacheDisk.best", interval) }
    do {
      var needsCleanup = false
      let matches = try candidates(
        lookup, classes: classes, search: &search, needsCleanup: &needsCleanup)
      var selected: Match?
      for candidate in matches {
        let minimum = selected?.count ?? lookup.threshold
        guard candidate.length > minimum else { break }
        do {
          let state = try read(candidate.file.url, record: candidate.record, cache: cache)
          if let count = score(state, candidate.shared), count > minimum {
            selected = Match(
              file: candidate.file, state: state, shared: candidate.shared, count: count)
          }
        } catch {
          search.failed(candidate.length)
          needsCleanup = true
          discard(candidate.file.url, error: error)
          continue
        }
      }
      if needsCleanup { cleanup() }
      guard let selected else { return nil }
      let state = selected.state
      var tensors =
        state.states.flatMap(\.self)
        + state.checkpoints.flatMap { $0.layers.values.flatMap(\.self) }
      if let features = state.features { tensors.append(features) }
      if let features = state.reply?.features { tensors.append(features) }
      eval(tensors)
      promote(selected.file.url)
      return (state, selected.shared)
    } catch {
      log.error("cache.restore_failed \(error.localizedDescription, privacy: .public)")
      return nil
    }
  }
}
