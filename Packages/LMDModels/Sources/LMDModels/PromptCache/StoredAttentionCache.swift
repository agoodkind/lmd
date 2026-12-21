//
//  StoredAttentionCache.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

import struct LMDWeights.AttentionStateError

/// BF16 stores keys and values together. Quantized formats pair each projection with its scales.
public class StoredAttentionCache: BaseKVCache, StoredAttentionLayer {
  private static let metadataCount = 3
  private static let rank = 4
  private static let tokenAxis = 2
  private static let valueCodes = 2
  private static let valueScales = 3

  class var encoding: AttentionCacheFormat { .bf16 }
  public var format: AttentionCacheFormat { Self.encoding }
  public var arrayCount: Int { format.arrayCount }
  public let kvHeads: Int
  public let headDim: Int
  private let first = KVCacheSimple()
  private let second: KVCacheSimple?

  required init(validatedHeads: Int, headDim: Int) {
    self.kvHeads = validatedHeads
    self.headDim = headDim
    self.second = Self.encoding == .bf16 ? nil : KVCacheSimple()
    super.init()
  }

  public required convenience init(kvHeads: Int, headDim: Int) throws {
    do {
      try Self.encoding.validate(kvHeads: kvHeads, headDim: headDim)
    } catch {
      throw KVCacheError(message: error.message)
    }
    self.init(validatedHeads: kvHeads, headDim: headDim)
  }

  public static func register() throws {
    try registerKVCacheType(StoredAttentionCache.self)
    try registerKVCacheType(SignedInt8AttentionCache.self)
    try registerKVCacheType(Qwen4NVFP4Cache.self)
  }

  public static func make(
    kvHeads: Int, headDim: Int, format: AttentionCacheFormat
  ) throws -> StoredAttentionCache {
    switch format {
    case .bf16: try StoredAttentionCache(kvHeads: kvHeads, headDim: headDim)
    case .int8: try SignedInt8AttentionCache(kvHeads: kvHeads, headDim: headDim)
    case .nvfp4: try Qwen4NVFP4Cache(kvHeads: kvHeads, headDim: headDim)
    }
  }

  override public class var serializedClassName: String? { encoding.serializedName }

  override public class func restore(
    state: [MLXArray], metaState: [String]
  ) throws -> any KVCache {
    guard metaState.count == metadataCount, let length = Int(metaState[0]),
      let heads = Int(metaState[1]), let width = metaState.last.flatMap(Int.init)
    else { throw KVCacheError(message: "Invalid attention cache metadata.") }
    let result = try self.init(kvHeads: heads, headDim: width)
    guard result.accepts(state, metadata: metaState, length: length) else {
      throw KVCacheError(message: "Invalid attention cache tensors.")
    }
    do {
      try encoding.validateContents(state)
    } catch let error as AttentionStateError {
      throw KVCacheError(message: error.message)
    }
    result.state = state
    return result
  }

  public func metadata(length: Int) -> [String] {
    [String(length), String(kvHeads), String(headDim)]
  }

  public func accepts(_ state: [MLXArray], metadata: [String], length: Int) -> Bool {
    guard metadata == self.metadata(length: length) else { return false }
    return length == 0 ? state.isEmpty : valid(state, length: length)
  }

  private func valid(_ arrays: [MLXArray], length: Int) -> Bool {
    format.accepts(arrays, length: length, heads: kvHeads, width: headDim)
  }

  override public var metaState: [String] {
    get { metadata(length: offset) }
    set {
      precondition(
        newValue == metadata(length: offset), "Cache metadata must match the restored state.")
    }
  }

  override public var state: [MLXArray] {
    get { offset == 0 ? [] : first.state + (second?.state ?? []) }
    set {
      guard !newValue.isEmpty else {
        trim(offset)
        return
      }
      precondition(
        newValue[0].ndim == Self.rank && valid(newValue, length: newValue[0].dim(Self.tokenAxis)))
      first.state = [newValue[0], newValue[1]]
      if let second {
        second.state = [newValue[Self.valueCodes], newValue[Self.valueScales]]
      }
      offset = first.offset
    }
  }

  override public func innerState() -> [MLXArray] {
    first.innerState() + (second?.innerState() ?? [])
  }

  override public func copy() -> any KVCache {
    let clone = Self(validatedHeads: kvHeads, headDim: headDim)
    clone.state = state.map { $0[.ellipsis] }
    return clone
  }

  override public var isTrimmable: Bool { true }

  @discardableResult
  override public func trim(_ count: Int) -> Int {
    let trimmed = first.trim(max(0, count))
    second?.trim(trimmed)
    offset = first.offset
    return trimmed
  }

  /// Restore a reply suffix without rounding the values a second time.
  public func appendPacked(_ state: [MLXArray]) {
    precondition(state.count == arrayCount && state[0].ndim == Self.rank)
    let length = state[0].dim(Self.tokenAxis)
    precondition(valid(state, length: length))
    precondition(offset <= Int(Int32.max) - length)
    if let existing = first.innerState().first {
      precondition(existing.dim(0) == state[0].dim(0))
    }
    _ = first.update(keys: state[0], values: state[1])
    if let second {
      _ = second.update(keys: state[Self.valueCodes], values: state[Self.valueScales])
    }
    offset = first.offset
  }

  override public func currentKeyValues() -> (keys: MLXArray, values: MLXArray)? {
    guard offset != 0 else { return nil }
    return format.decode(state, dtype: format == .bf16 ? .bfloat16 : .float32)
  }

  override public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
    appendPacked(format.encode(keys: keys, values: values))
    return format.decode(state, dtype: keys.dtype)
  }

  public func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    appendPacked(format.encode(keys: keys, values: values))
    return attend(queries: queries, arrays: state, scale: scale, mask: mask)
  }

  public func updateAndAttend(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, rows: MLXArray
  ) -> MLXArray {
    appendPacked(format.encode(keys: keys, values: values))
    let indices = rows[.ellipsis, .newAxis]
    let selected = state.map { takeAlong($0, indices, axis: Self.tokenAxis) }
    return attend(queries: queries, arrays: selected, scale: scale, mask: .none)
  }

  private func attend(
    queries: MLXArray,
    arrays: [MLXArray],
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    if format != .nvfp4 {
      let (keys, values) = format.decode(arrays, dtype: queries.dtype)
      return MLXFast.scaledDotProductAttention(
        queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }
    return quantizedCacheAttention(
      queries: queries,
      quantizedKeys: (arrays[0], arrays[1], nil),
      quantizedValues: (arrays[Self.valueCodes], arrays[Self.valueScales], nil),
      scale: scale,
      mask: mask,
      groupSize: AttentionCacheFormat.nvfp4GroupSize,
      bits: AttentionCacheFormat.nvfp4Bits,
      mode: .nvfp4)
  }
}

// MARK: - SignedInt8AttentionCache

private final class SignedInt8AttentionCache: StoredAttentionCache {
  override static var encoding: AttentionCacheFormat { .int8 }
}

// MARK: - Qwen4NVFP4Cache

/// Qwen4 uses NVFP4 for attention and keeps the indexer's keys and values uncompressed.
public final class Qwen4NVFP4Cache: StoredAttentionCache {
  override static var encoding: AttentionCacheFormat { .nvfp4 }
}
