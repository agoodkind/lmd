//
//  CompressedPromptLayer.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import LMDModels
import MLX
import MLXLLM
import MLXLMCommon

/// Each attention layer resolves its own group size from the head dimensions.
public struct AffinePromptLayout {
  private let identity: String

  public init?(cache: [KVCache], bits: Int?) {
    guard let bits, !cache.isEmpty else { return nil }
    var groups = [String]()
    for entry in cache {
      guard case .affine(let layer)? = CompressedPromptLayer(entry), layer.bits == bits else {
        return nil
      }
      groups.append(String(layer.groupSize))
    }
    identity = "affine\(bits):v1:" + groups.joined(separator: ",")
  }

  public func scope(_ base: PromptCacheScope) -> PromptCacheScope {
    PromptCacheScope(digest: identity + ":" + (base.digest ?? ""), generation: base.generation)
  }
}

// MARK: - CompressedPromptLayer

/// TurboQuant also uses eight-bit affine storage for protected boundary layers.
public enum CompressedPromptLayer: PromptLayerFormat {
  private static let widthAxis = 3

  private enum Turbo {
    static let valueIndex = 2
    static let tokenTensors = 4
    static let totalTensors = 5
    static let metadataCount = 6
    static let widthIndex = 5
    static let formatIndex = 4
  }

  private enum Affine {
    static let lowBits = 4
    static let highBits = 8
    static let smallGroup = 32
    static let mediumGroup = 64
    static let largeGroup = 128
    static let groupSizes = [smallGroup, mediumGroup, largeGroup]
    static let tokenTensors = 6
    static let valueIndex = 3
    static let biasOffset = 2
  }

  case affine(QuantizedKVCache)
  case stored(StoredAttentionCache)
  case turbo(TurboQuantKVCache, TurboKVPrecision)

  public init?(_ layer: KVCache) {
    if type(of: layer) == TurboQuantKVCache.self, let turbo = layer as? TurboQuantKVCache,
      let precision = TurboKVPrecision(layer: turbo)
    {
      self = .turbo(turbo, precision)
    } else if type(of: layer) == QuantizedKVCache.self, let affine = layer as? QuantizedKVCache,
      [Affine.lowBits, Affine.highBits].contains(affine.bits), affine.mode == .affine,
      Affine.groupSizes.contains(affine.groupSize)
    {
      self = .affine(affine)
    } else if let packed = layer as? StoredAttentionCache {
      self = .stored(packed)
    } else {
      return nil
    }
  }

  public var identifier: String {
    switch self {
    case let .turbo(layer, precision):
      return precision.identifier + ":" + layer.metaState[Turbo.formatIndex]
    case .affine(let layer): return "affine\(layer.bits):v1:\(layer.groupSize)"
    case .stored(let layer): return layer.promptIdentifier
    }
  }

  // TurboQuant stores its calibration vector after the four token tensors.
  var tokenTensorCount: Int {
    switch self {
    case .turbo: return Turbo.tokenTensors
    case .affine: return Affine.tokenTensors
    case .stored(let layer): return layer.arrayCount
    }
  }

  public func metadata(_ saved: [String], length: Int) -> [String] {
    var result = saved
    switch self {
    case .affine: result[1] = String(length)
    case .turbo, .stored: result[0] = String(length)
    }
    return result
  }

  public func accepts(_ state: [MLXArray], metadata: [String], length: Int) -> Bool {
    guard length > 0, let first = state.first, first.ndim == PromptTensor.rank, first.dim(1) > 0
    else {
      return false
    }
    let shape = [1, first.dim(1), length]
    switch self {
    case let .turbo(layer, precision):
      guard metadata.count == Turbo.metadataCount, metadata[0] == String(length),
        metadata[1...Turbo.formatIndex] == layer.metaState[1...Turbo.formatIndex],
        let width = Int32(metadata[Turbo.widthIndex]), width > 0,
        state.count == Turbo.tokenTensors || state.count == Turbo.totalTensors
      else { return false }
      for (index, bits) in [(0, precision.keyBits), (Turbo.valueIndex, precision.valueBits)] {
        let packed = shape + [(Int(width) * bits + UInt32.bitWidth - 1) / UInt32.bitWidth]
        guard state[index].shape == packed, state[index].dtype == .uint32,
          state[index + 1].shape == shape, state[index + 1].dtype == .float32
        else { return false }
      }
      return state.count == Turbo.tokenTensors
        || (state[Turbo.tokenTensors].shape == [Int(width)]
          && state[Turbo.tokenTensors].dtype == .float32)
    case .stored(let layer):
      return layer.acceptsPrompt(state, metadata: metadata, length: length)
    case .affine(let layer):
      var expected = layer.metaState
      expected[1] = String(length)
      guard metadata == expected, state.count == Affine.tokenTensors else { return false }
      for index in [0, Affine.valueIndex] {
        let weights = state[index]
        let scale = state[index + 1]
        let bias = state[index + Affine.biasOffset]
        guard weights.ndim == PromptTensor.rank, weights.dim(Self.widthAxis) > 0,
          weights.dtype == .uint32,
          weights.shape.prefix(Self.widthAxis).elementsEqual(shape),
          scale.ndim == PromptTensor.rank, scale.shape.prefix(Self.widthAxis).elementsEqual(shape),
          scale.dim(Self.widthAxis) * layer.groupSize == weights.dim(Self.widthAxis)
            * (UInt32.bitWidth / layer.bits),
          [.float16, .bfloat16, .float32].contains(scale.dtype),
          bias.shape == scale.shape, bias.dtype == scale.dtype
        else { return false }
      }
      return true
    }
  }
}

// MARK: - AttentionCacheFormat

extension AttentionCacheFormat {
  public var promptPrefix: String { "\(promptName):v1:" }

  private var promptName: String {
    switch self {
    case .bf16: "bf16"
    case .int8: "int8-symmetric"
    case .nvfp4: "qwen4-nvfp4"
    }
  }
}

// MARK: - StoredAttentionCache

extension StoredAttentionCache {
  var promptIdentifier: String { format.promptPrefix + "\(kvHeads):\(headDim)" }

  public func acceptsPrompt(_ arrays: [MLXArray], metadata: [String], length: Int) -> Bool {
    guard let first = arrays.first, first.ndim == PromptTensor.rank, first.dim(0) == 1
    else { return false }
    return accepts(arrays, metadata: metadata, length: length)
  }
}

// MARK: - KVCache

extension KVCache {
  var compressedPromptState: Bool {
    self is TurboQuantKVCache || self is QuantizedKVCache || self is StoredAttentionCache
  }

  public var recurrentPromptState: Bool { self is MambaCache || self is Qwen4RecurrentCache }
}
