//
//  PromptCacheDisk.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import MLXLLM
import MLXLMCommon
import os

private let log = AppLogger.logger(category: "PromptCacheDisk")

// MARK: - PromptCacheDisk

/// PromptCache serializes reads and writes to this store.
public struct PromptCacheDisk: Sendable {
  public let directory: URL
  let fingerprint: String
  let budget: Int64
  let recurrentSnapshot: RecurrentSnapshot
  let stateFormat: RecurrentStatePrecision
  public let attentionFormat: AttentionCacheFormat?
  public let storesStandardDraft: Bool
  public let storesNativeMTP: Bool

  struct PromptKey: Hashable, Sendable {
    let model: String
    let salt: String?
    let tokens: SHA256.Digest
    let classes: [String]

    init(_ record: Record) {
      model = record.fingerprint
      salt = record.saltDigest
      tokens = record.tokens.withUnsafeBytes { SHA256.hash(data: $0) }
      classes = record.classes
    }

    func hash(into hasher: inout Hasher) {
      hasher.combine(model)
      hasher.combine(salt)
      hasher.combine(tokens)
      hasher.combine(classes)
    }
  }

  // The quota scan indexes surviving records. A path only identifies a candidate for comparison.
  let snapshots = OSAllocatedUnfairLock(initialState: [PromptKey: URL]())

  struct File {
    private static let digestCharacters = 64
    let url: URL
    let modified: Date
    let bytes: Int64

    var isBlock: Bool { url.lastPathComponent.hasSuffix(".block.safetensors") }
    var id: String { String(url.lastPathComponent.prefix(Self.digestCharacters)) }
  }

  public struct Execution: Sendable {
    public var vision = false
    public var ggufProjectorURL: URL?
    public var streamExperts = false
    public var adapterDigest: String?
    public var coreMLPrefill: URL?
    public var dflash: (weights: URL, blockSize: Int)?
    public var dflashMaskURL: URL?
    public var standardDraft: (model: URL, tokens: Int)?
    public var nativeMTP: Int?
    public var recurrentSnapshot: RecurrentSnapshot = .exact
    public var stateFormat: RecurrentStatePrecision = .fp32
    public var attentionFormat: AttentionCacheFormat?

    public init(
      recurrentSnapshot: RecurrentSnapshot = .exact,
      standardDraft: (model: URL, tokens: Int)? = nil
    ) {
      self.recurrentSnapshot = recurrentSnapshot
      self.standardDraft = standardDraft
    }
  }

  public struct Usage: Sendable {
    public let entries: Int
    public let bytes: Int64
    public let budget: Int64
  }

  public struct Lookup: Sendable {
    let tokens: [Int]
    let digest: String?
    let threshold: Int
    let maximum: Int

    public init(tokens: [Int], digest: String?, exceeding: Int, limit: Int? = nil) {
      self.tokens = tokens
      self.digest = digest
      threshold = max(0, exceeding)
      maximum = min(tokens.count, limit ?? tokens.count)
    }
  }

  public init(
    model: URL,
    contextSize: Int?,
    budget: Int64,
    execution: Execution = .init(),
    root: URL = URL.cachesDirectory.appendingPathComponent("io.goodkind.lmd/prompts")
  ) throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("PromptCacheDisk.init")
    defer { signposter.endInterval("PromptCacheDisk.init", interval) }
    let path = model.standardizedFileURL
    let name = Self.digest(Data(path.path.utf8))
    directory = root.appendingPathComponent(name)
    self.budget = budget
    recurrentSnapshot = execution.recurrentSnapshot
    stateFormat = execution.stateFormat
    attentionFormat = execution.attentionFormat
    storesStandardDraft = execution.standardDraft != nil
    storesNativeMTP = execution.nativeMTP != nil
    fingerprint = try Self.modelFingerprint(
      path: path, contextSize: contextSize, execution: execution)
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    log.debug("cache.opened budget=\(budget, privacy: .public)")
    try trim()
  }

  enum StoreError: LocalizedError {
    case incompleteModel, invalidSnapshot

    var errorDescription: String? {
      switch self {
      case .incompleteModel: "Cannot identify model weights and tokenizer for disk prompt caching."
      case .invalidSnapshot: "Prompt cache snapshot failed validation."
      }
    }
  }

  func files() throws -> [File] {
    let keys: Set<URLResourceKey> = [
      .fileSizeKey, .contentModificationDateKey, .isRegularFileKey, .isSymbolicLinkKey,
    ]
    let urls = try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles)
    let records = try urls.compactMap { url -> File? in
      guard url.lastPathComponent.wholeMatch(of: #/[a-f0-9]{64}(\.block)?\.safetensors/#) != nil
      else {
        return nil
      }
      let values = try url.resourceValues(forKeys: keys)
      guard values.isRegularFile == true, values.isSymbolicLink == false,
        let size = values.fileSize, let date = values.contentModificationDate
      else { return nil }
      return File(url: url, modified: date, bytes: Int64(size))
    }
    return records.sorted { $0.modified > $1.modified }
  }

  func trim(prefer newest: URL? = nil) throws {
    var inventory = try files()
    if let newest,
      let index = inventory.firstIndex(where: { file in
        file.url.lastPathComponent == newest.lastPathComponent
      })
    {
      inventory.insert(inventory.remove(at: index), at: 0)
    }
    let blocks = Dictionary(uniqueKeysWithValues: inventory.filter(\.isBlock).map { ($0.id, $0) })
    var retained = Set<String>()
    var prompts = [PromptKey: URL]()
    var remaining = budget
    // Charge a block once, to the newest surviving snapshot that needs it.
    for file in inventory where !file.isBlock {
      guard file.bytes <= remaining else {
        try remove(file.url)
        continue
      }
      let needed: Set<String>
      let key: PromptKey
      do {
        let record = try header(file.url)
        key = PromptKey(record)
        needed = Set(record.blocks ?? []).subtracting(retained)
      } catch {
        discard(file.url, error: error)
        continue
      }
      var available = remaining - file.bytes
      let fits = needed.allSatisfy { id in
        guard let block = blocks[id], block.bytes <= available else { return false }
        available -= block.bytes
        return true
      }
      guard fits, prompts[key] == nil else {
        try remove(file.url)
        continue
      }
      prompts[key] = file.url
      remaining = available
      retained.formUnion(needed)
    }
    for (id, block) in blocks where !retained.contains(id) {
      try remove(block.url)
    }
    snapshots.withLock { [prompts] in $0 = prompts }
    log.debug("cache.trimmed entries=\(prompts.count, privacy: .public)")
  }

  public func usage() throws -> Usage {
    let stored = try files()
    return Usage(
      entries: stored.count { !$0.isBlock },
      bytes: stored.reduce(0) { $0 + $1.bytes },
      budget: budget)
  }

  public func clear() throws {
    snapshots.withLock { $0.removeAll() }
    for file in try files() {
      try remove(file.url)
    }
    log.info("cache.cleared")
  }

  func classes(for cache: [KVCache]) -> [String]? {
    guard !cache.isEmpty else { return nil }
    var classes: [String] = []
    for layer in cache {
      if layer.recurrentPromptState, (layer as? ArraysCache)?.recurrentState != stateFormat {
        return nil
      }
      if type(of: layer) == KVCacheSimple.self,
        let simple = layer as? KVCacheSimple, !simple.turboQuantEnabled
      {
        classes.append("simple")
      } else if let compressed = CompressedPromptLayer(layer) {
        classes.append(compressed.identifier)
      } else if type(of: layer) == RotatingKVCache.self {
        classes.append("rotating")
      } else if type(of: layer) == MambaCache.self {
        classes.append("mamba")
      } else if let qwen4 = layer as? Qwen4RecurrentCache, let kind = Recurrent(qwen4: qwen4) {
        classes.append(kind.rawValue)
      } else {
        return nil
      }
    }
    return classes
  }

  func promote(_ url: URL) {
    do {
      try FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: url.path)
      log.debug("cache.promoted")
    } catch {
      log.error("cache.timestamp_failed error=\(error.localizedDescription, privacy: .public)")
    }
  }

  private func remove(_ url: URL) throws {
    try FileManager.default.removeItem(at: url)
    log.debug("cache.removed")
  }

  func discard(_ url: URL, error: Error) {
    log.error("cache.invalid_snapshot error=\(error.localizedDescription, privacy: .public)")
    do { try remove(url) } catch {
      log.error("cache.cleanup_failed error=\(error.localizedDescription, privacy: .public)")
    }
  }
}
