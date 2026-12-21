//
//  ReplyCheckpoint.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import LMDModels
import MLX
import MLXLMCommon

/// Store only the extra keys and values. Dropping this tail preserves the original prompt.
public struct ReplyCheckpoint {
  public static let pageSize = 32
  public let tokens: [Int]
  private let promptCount: Int
  public let layers: [[MLXArray]]
  public let durable: Bool
  public let features: MLXArray?

  public init(
    tokens: ArraySlice<Int>,
    states: [[MLXArray]],
    promptCount: Int,
    durable: Bool,
    recurrent: Set<Int> = [],
    features: MLXArray? = nil
  ) {
    self.tokens = Array(tokens)
    self.promptCount = promptCount
    self.durable = durable
    self.features = features
    let range = promptCount..<(promptCount + tokens.count)
    self.layers = states.enumerated().map { index, layer in
      if recurrent.contains(index) { return layer.map(detachedArray) }
      return PromptCacheBlock([layer], range: range).layers[0]
    }
  }

  public static func match(shared: Int, promptCount: Int) -> Int {
    guard shared > promptCount else { return shared }
    return max(promptCount, shared - shared % pageSize)
  }

  public func match(_ input: [Int], promptCount: Int) -> Int {
    var matched = promptCount
    for (token, saved) in zip(input.dropFirst(promptCount), tokens) {
      guard token == saved else { break }
      matched += 1
    }
    return Self.match(shared: matched, promptCount: promptCount)
  }

  @discardableResult
  public func append(to cache: [KVCache], count: Int) -> Bool {
    guard cache.count == layers.count, count > 0, count <= tokens.count else { return false }
    // Check every packed tail before changing the recurrent state or the indexer.
    for (layer, extra) in zip(cache, layers) {
      guard let packed = layer as? StoredAttentionCache else { continue }
      guard packed.offset == promptCount, count <= Int(Int32.max) - promptCount,
        packed.acceptsPrompt(
          extra, metadata: packed.metadata(length: tokens.count), length: tokens.count)
      else { return false }
    }
    for (layer, extra) in zip(cache, layers) {
      if layer.recurrentPromptState {
        var target = layer
        target.state = extra.map(detachedArray)
      } else if let packed = layer as? StoredAttentionCache {
        packed.appendPacked(
          count == tokens.count ? extra : extra.map { $0[.ellipsis, ..<count, 0...] })
      } else {
        _ = layer.update(
          keys: extra[0][.ellipsis, ..<count, 0...],
          values: extra[1][.ellipsis, ..<count, 0...])
      }
    }
    return true
  }
}

// MARK: - ReplyFingerprint

/// A fingerprint detects a replay after memory pressure releases the corresponding tensors.
public struct ReplyFingerprint {
  public let scope: String?
  public let length: Int
  public let digest: SHA256.Digest

  public init(scope: String?, prompt: [Int], generated: [Int]) {
    self.scope = scope
    let width = ReplyCheckpoint.pageSize - prompt.count % ReplyCheckpoint.pageSize
    length = prompt.count + width
    var hash = SHA256()
    prompt.withUnsafeBytes { hash.update(bufferPointer: $0) }
    generated.prefix(width).withUnsafeBytes { hash.update(bufferPointer: $0) }
    digest = hash.finalize()
  }

  public func matches(_ input: [Int], scope: String?) -> Bool {
    guard self.scope == scope, input.count >= length else { return false }
    return input.prefix(length).withUnsafeBytes { bytes in
      var hash = SHA256()
      hash.update(bufferPointer: bytes)
      return hash.finalize() == digest
    }
  }
}
