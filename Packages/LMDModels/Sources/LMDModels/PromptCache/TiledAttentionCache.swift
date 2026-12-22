//
//  TiledAttentionCache.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

public protocol ActiveAttentionTileStorage: ActiveAttentionStorage {
  func allocateLayers(_ count: Int) -> Int
  func tileBytes(kvHeads: Int, headDim: Int, dtype: DType) throws -> Int64
  func recordFailure(_ error: any Error)
  func write(layer: Int, tile: Int, keys: MLXArray, values: MLXArray) throws
  func read(layer: Int, tile: Int) throws -> (keys: MLXArray, values: MLXArray)
}

// MARK: - AttentionShape

private struct AttentionShape: Equatable {
  let heads: Int
  let dimension: Int
  let dtype: DType

  static let rank = 4
  static let tokens = 2
  static let width = 3
}

// MARK: - TiledAttentionCache

/// Each request keeps recent tokens in memory and stores older blocks on disk.
public final class TiledAttentionCache: BaseKVCache, ActiveAttentionLayer {
  public static let tileSize = 256
  public static let queryBlockSize = 64
  private let storage: any ActiveAttentionTileStorage
  public var store: any ActiveAttentionStorage { storage }
  private let layer: Int
  private let storageLayer: Int
  private var protectedTail = 0

  private typealias Tile = (keys: MLXArray, values: MLXArray)

  private var tail: Tile?
  private var spilled = 0
  private var geometry: AttentionShape?

  private final class Binding {
    weak var model: (any LanguageModel)?
    let count: Int
    let base: Int

    init(model: any LanguageModel, count: Int, base: Int) {
      self.base = base
      self.model = model
      self.count = count
    }
  }

  private let binding: Binding

  private init(storage: any ActiveAttentionTileStorage, layer: Int, binding: Binding) {
    self.storage = storage
    self.layer = layer
    self.storageLayer = binding.base + layer
    self.binding = binding
    super.init()
  }

  public static func layers(
    for model: any LanguageModel & KVCacheDimensionProvider, storage: any ActiveAttentionTileStorage
  ) -> [KVCache] {
    let count = model.kvHeads.count
    let group = Binding(model: model, count: count, base: storage.allocateLayers(count))
    return (0..<count).map { TiledAttentionCache(storage: storage, layer: $0, binding: group) }
  }

  public func protectTail(_ count: Int) {
    protectedTail = count
  }

  public func validateLayers(_ cache: [KVCache], model: (any LanguageModel)?, position: Int?) throws
  {
    guard let owner = binding.model, model == nil || owner === model, binding.count == cache.count,
      position == nil || offset == position,
      cache.enumerated().allSatisfy({ index, entry in
        guard let live = entry as? TiledAttentionCache else { return false }
        return live.binding === binding && live.storage.id == storage.id
          && live.layer == index && live.offset == offset
          && live.offset == live.spilled * Self.tileSize + live.residentTokens
      })
    else {
      throw KVCacheError(message: "Use all active SSD layers in order from this request and model.")
    }
    try storage.checkOpen()
  }

  override public func innerState() -> [MLXArray] {
    guard let tail else { return [] }
    return [tail.keys, tail.values]
  }

  private var residentTokens: Int { tail?.keys.dim(AttentionShape.tokens) ?? 0 }
  override public var maxTrimCount: Int { residentTokens }
  override public var isTrimmable: Bool { spilled == 0 }

  override public func isTrimmable(after positions: Int) -> Bool {
    positions >= 0 && spilled == 0 && positions <= Self.tileSize - residentTokens
  }

  @discardableResult
  override public func trim(_ count: Int) -> Int {
    guard let tail, count > 0, count <= residentTokens else { return 0 }
    let remaining = residentTokens - count
    self.tail =
      remaining == 0
      ? nil
      : (
        tail.keys[.ellipsis, ..<remaining, 0...], tail.values[.ellipsis, ..<remaining, 0...]
      )
    offset -= count
    return count
  }

  override public func copy() -> any KVCache {
    storage.recordFailure(KVCacheError(message: "Active SSD caches cannot fork request storage."))
    return TiledAttentionCache(storage: storage, layer: layer, binding: binding)
  }

  override public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
    storage.recordFailure(
      KVCacheError(message: "Use attentionWithCacheUpdate for active SSD storage."))
    return (keys, values)
  }

  public func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    do {
      return try attend(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    } catch {
      // The model cannot throw here. The iterator checks for storage errors before each token.
      storage.recordFailure(error)
      return MLXArray.zeros(like: queries)
    }
  }

  private func validatedShape(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float
  ) throws -> AttentionShape {
    try storage.checkOpen()
    guard keys.ndim == AttentionShape.rank, queries.ndim == AttentionShape.rank, keys.dim(0) == 1,
      queries.dim(0) == 1,
      keys.shape == values.shape,
      keys.dim(AttentionShape.tokens) == queries.dim(AttentionShape.tokens),
      keys.dim(AttentionShape.width) == queries.dim(AttentionShape.width),
      keys.shape.allSatisfy({ $0 > 0 }), queries.dim(1) > 0,
      queries.dim(1).isMultiple(of: keys.dim(1)),
      queries.dim(1) <= Int(Int32.max) / Self.queryBlockSize / Self.tileSize,
      [queries.dtype, keys.dtype, values.dtype].allSatisfy({ type in
        [.float16, .bfloat16, .float32].contains(type)
      }),
      scale.isFinite,
      offset <= Int(Int32.max) - keys.dim(AttentionShape.tokens),
      offset == spilled * Self.tileSize + residentTokens
    else {
      throw KVCacheError(message: "Invalid active SSD attention geometry, precision or offset.")
    }
    // MLX promotes mixed F16, BF16 and F32 projections to F32 before attention.
    let dtype: DType =
      keys.dtype == queries.dtype && values.dtype == queries.dtype ? queries.dtype : .float32
    let layout = AttentionShape(
      heads: keys.dim(1), dimension: keys.dim(AttentionShape.width), dtype: dtype)
    if let geometry, geometry != layout {
      throw KVCacheError(
        message: "The active attention layer changed its head dimensions or precision.")
    }
    _ = try storage.tileBytes(kvHeads: layout.heads, headDim: layout.dimension, dtype: layout.dtype)
    geometry = layout
    return layout
  }

  private func attend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask: MLXFast.ScaledDotProductAttentionMaskMode
  ) throws -> MLXArray {
    let layout = try validatedShape(queries: queries, keys: keys, values: values, scale: scale)
    let dtype = layout.dtype
    let typedKeys = keys.asType(dtype)
    let typedValues = values.asType(dtype)
    let length = queries.dim(AttentionShape.tokens)
    let total = offset + length
    let visibility = try Visibility(mask, heads: queries.dim(1), length: length, total: total)
    var blocks = stride(from: 0, to: length, by: Self.queryBlockSize).map { start in
      QueryBlock(
        queries: queries,
        range: start..<min(start + Self.queryBlockSize, length),
        kvHeads: keys.dim(1))
    }
    func reduce(_ tile: Tile, at start: Int) throws {
      try Task.checkCancellation()
      guard tile.keys.shape == tile.values.shape, tile.keys.ndim == AttentionShape.rank,
        tile.keys.dim(0) == 1, tile.keys.dim(1) == layout.heads,
        tile.keys.dim(AttentionShape.width) == layout.dimension,
        tile.keys.dtype == layout.dtype, tile.values.dtype == layout.dtype,
        tile.keys.dim(AttentionShape.tokens) == min(Self.tileSize, total - start)
      else { throw KVCacheError(message: "The active SSD tile does not match the current layer.") }
      let transposed = tile.keys.asType(.float32).swappedAxes(
        AttentionShape.tokens, AttentionShape.width)
      let floatValues = tile.values.asType(.float32)
      for index in blocks.indices {
        try Task.checkCancellation()
        try blocks[index].accumulate(
          tile: (transposed, floatValues),
          start: start,
          offset: offset,
          scale: scale,
          visibility: visibility)
      }
    }

    // Finish every query block before loading another tile. A lazy reduction would retain
    // all previous reads until the final output evaluation.
    for index in 0..<spilled {
      try Task.checkCancellation()
      try autoreleasepool {
        let tile = try storage.read(layer: storageLayer, tile: index)
        try reduce(tile, at: index * Self.tileSize)
      }
    }

    let retained = try append(typedKeys, typedValues, reduce: reduce)
    if case .mask = visibility {
      let valid = all(stacked(blocks.map(\.hasSupport)))
      try checkedEval(valid)
      guard valid.item(Bool.self) else {
        throw KVCacheError(message: "An active attention query must see at least one key.")
      }
    }
    let result = concatenated(blocks.map(\.output), axis: AttentionShape.tokens).asType(dtype)
    try checkedEval(result, retained.0, retained.1)
    tail = retained
    offset = total
    return result
  }

  private func append(
    _ typedKeys: MLXArray,
    _ typedValues: MLXArray,
    reduce: (Tile, Int) throws -> Void
  ) throws -> Tile {
    // Keep draft tokens in memory until the model accepts them. A disk block cannot shrink.
    let joinedK =
      tail.map { concatenated([$0.keys, typedKeys], axis: AttentionShape.tokens) } ?? typedKeys
    let joinedV =
      tail.map { concatenated([$0.values, typedValues], axis: AttentionShape.tokens) }
      ?? typedValues
    let count = joinedK.dim(AttentionShape.tokens)
    let base = spilled * Self.tileSize
    var firstResident = 0
    for start in stride(from: 0, to: count, by: Self.tileSize) {
      let end = min(count, start + Self.tileSize)
      let tile: Tile = (
        joinedK[.ellipsis, start..<end, 0...], joinedV[.ellipsis, start..<end, 0...]
      )
      try reduce(tile, base + start)
      if end - start == Self.tileSize, count - end > protectedTail {
        try storage.write(layer: storageLayer, tile: spilled, keys: tile.keys, values: tile.values)
        spilled += 1
        firstResident = end
      }
    }
    return (
      materializedCacheState(joinedK[.ellipsis, firstResident..., 0...]),
      materializedCacheState(joinedV[.ellipsis, firstResident..., 0...])
    )
  }
}

// MARK: - Visibility

private enum Visibility {
  case causal
  case full
  case mask(MLXArray)

  init(_ mask: MLXFast.ScaledDotProductAttentionMaskMode, heads: Int, length: Int, total: Int)
    throws
  {
    let supplied: MLXArray
    switch mask {
    case .none:
      self = .full
      return
    case .causal:
      self = .causal
      return
    case .array(let array): supplied = array
    case .arrays(let arrays):
      guard arrays.count == 1, let array = arrays.first else {
        throw KVCacheError(message: "Use one active attention mask.")
      }
      supplied = array
    }
    let shape = [1, heads, length, total]
    guard supplied.ndim <= AttentionShape.rank,
      supplied.dtype == .bool || supplied.dtype.isFloatingPoint,
      zip(supplied.shape.reversed(), shape.reversed()).allSatisfy({ $0 == 1 || $0 == $1 })
    else { throw KVCacheError(message: "The active attention mask does not match the prompt.") }
    self = .mask(
      supplied.reshaped(
        Array(repeating: 1, count: AttentionShape.rank - supplied.ndim) + supplied.shape))
  }

  func apply(_ scores: MLXArray, query: Range<Int>, keys: Range<Int>, offset: Int) -> MLXArray {
    switch self {
    case .full:
      return scores
    case .causal:
      guard keys.upperBound > offset + query.lowerBound + 1 else { return scores }
      let positions = MLXArray(query).expandedDimensions(axis: -1) + offset
      return MLX.where(positions .>= MLXArray(keys), scores, -Float.infinity)
    case .mask(let array):
      let queryRange = array.dim(AttentionShape.tokens) == 1 ? (0..<1) : query
      let keyRange = array.dim(AttentionShape.width) == 1 ? (0..<1) : keys
      let slice = array[.ellipsis, queryRange, keyRange]
      if array.dtype == .bool { return MLX.where(slice, scores, -Float.infinity) }
      return scores + slice.asType(.float32)
    }
  }
}

// MARK: - QueryBlock

/// Merge softmax statistics in FP32. Each query head uses its own maximum and denominator.
private struct QueryBlock {
  let range: Range<Int>
  let queries: MLXArray
  let heads: Int
  private var peak: MLXArray
  private var denominator: MLXArray
  private var weighted: MLXArray

  init(queries: MLXArray, range: Range<Int>, kvHeads: Int) {
    self.range = range
    heads = queries.dim(1)
    self.queries = queries[.ellipsis, range, 0...].asType(.float32)
      .reshaped(
        1, kvHeads, (queries.dim(1) / kvHeads) * range.count, queries.dim(AttentionShape.width))
    peak = MLXArray.full([1, heads, range.count, 1], values: MLXArray(-Float.infinity))
    denominator = MLXArray.zeros([1, heads, range.count, 1])
    weighted = MLXArray.zeros([1, heads, range.count, queries.dim(AttentionShape.width)])
  }

  mutating func accumulate(
    tile: (keys: MLXArray, values: MLXArray),
    start: Int,
    offset: Int,
    scale: Float,
    visibility: Visibility
  ) throws {
    if case .causal = visibility, start >= offset + range.upperBound { return }
    let count = tile.values.dim(AttentionShape.tokens)
    let logits = matmul(queries, tile.keys).reshaped(1, heads, range.count, count) * scale
    let scores = visibility.apply(
      logits, query: range, keys: start..<(start + count), offset: offset)
    let next = maximum(peak, scores.max(axis: -1, keepDims: true))
    // A mask may hide every row in a tile. Avoid subtracting two negative infinities.
    let origin = MLX.where(isFinite(next), next, Float.zero)
    let correction = exp(peak - origin)
    let weights = exp(scores - origin)
    let grouped = weights.reshaped(1, queries.dim(1), queries.dim(AttentionShape.tokens), count)
    let contribution = matmul(grouped, tile.values).reshaped(weighted.shape)
    weighted = weighted * correction + contribution
    denominator = denominator * correction + weights.sum(axis: -1, keepDims: true)
    peak = next
    try checkedEval(peak, denominator, weighted)
  }

  var hasSupport: MLXArray { all(denominator .> Float.zero) }

  var output: MLXArray {
    weighted / MLX.where(denominator .> Float.zero, denominator, Float(1))
  }
}
