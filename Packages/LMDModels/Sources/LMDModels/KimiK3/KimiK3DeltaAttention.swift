//
//  KimiK3DeltaAttention.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct KimiK3DeltaConfiguration: Decodable {
  let heads: Int
  let dimension: Int
  let kernel: Int
  let lowerBound: Float?
  let fullRankGate: KimiK3Flag?

  enum CodingKeys: String, CodingKey {
    case heads = "num_heads"
    case dimension = "head_dim"
    case kernel = "short_conv_kernel_size"
    case lowerBound = "gate_lower_bound"
    case fullRankGate = "use_full_rank_gate"
  }

  func projectionWidth(hidden: Int, epsilon: Float) throws -> Int {
    let (width, overflow) = heads.multipliedReportingOverflow(by: dimension)
    guard hidden > 0, heads > 0, dimension > 0, kernel > 0,
      !overflow, width <= Int.max / KimiK3Dimensions.projections, epsilon.isFinite, epsilon > 0,
      lowerBound.map({ $0.isFinite && $0 < 0 }) ?? true
    else { throw KimiK3DeltaError.invalidConfiguration }
    return width
  }
}

// MARK: - KimiK3DeltaError

enum KimiK3DeltaError: LocalizedError {
  case invalidConfiguration
  case invalidWeight(String)

  var errorDescription: String? {
    switch self {
    case .invalidConfiguration: "Kimi K3 linear attention has invalid dimensions or decay."
    case .invalidWeight(let name):
      "Kimi K3 linear attention has missing or incompatible tensor \(name)."
    }
  }
}

// MARK: - KimiK3ShortConvolution

final class KimiK3ShortConvolution: Module {
  @ModuleInfo var conv: Conv1d

  init(channels: Int, kernel: Int) {
    _conv.wrappedValue = Conv1d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      groups: channels,
      bias: false)
    super.init()
  }
}

// MARK: - KimiK3DeltaAttention

final class KimiK3DeltaAttention: Module {
  let config: KimiK3DeltaConfiguration
  let width: Int
  let hidden: Int
  @ModuleInfo(key: "qkv_proj") var qkv: Linear
  @ModuleInfo(key: "qkv_conv") var convolution: KimiK3ShortConvolution
  @ModuleInfo(key: "f_a_proj") var forgetA: Linear
  @ModuleInfo(key: "f_b_proj") var forgetB: Linear
  @ModuleInfo(key: "b_proj") var beta: Linear
  @ModuleInfo(key: "g_proj") var fullGate: Linear?
  @ModuleInfo(key: "g_a_proj") var gateA: Linear?
  @ModuleInfo(key: "g_b_proj") var gateB: Linear?
  @ParameterInfo(key: "A_log") var aLog: MLXArray
  @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
  @ModuleInfo(key: "o_norm") var norm: RMSNorm
  @ModuleInfo(key: "o_proj") var output: Linear

  init(_ config: KimiK3DeltaConfiguration, hidden: Int, epsilon: Float) throws {
    self.config = config
    self.hidden = hidden
    width = try config.projectionWidth(hidden: hidden, epsilon: epsilon)

    _qkv.wrappedValue = Linear(hidden, KimiK3Dimensions.projections * width, bias: false)
    _convolution.wrappedValue = KimiK3ShortConvolution(
      channels: KimiK3Dimensions.projections * width, kernel: config.kernel)
    _forgetA.wrappedValue = Linear(hidden, config.dimension, bias: false)
    _forgetB.wrappedValue = Linear(config.dimension, width, bias: false)
    _beta.wrappedValue = Linear(hidden, config.heads, bias: false)
    if config.fullRankGate == .enabled {
      _fullGate.wrappedValue = Linear(hidden, width, bias: false)
    } else {
      _gateA.wrappedValue = Linear(hidden, config.dimension, bias: false)
      _gateB.wrappedValue = Linear(config.dimension, width, bias: false)
    }
    _aLog.wrappedValue = MLXArray.zeros([config.heads])
    _dtBias.wrappedValue = MLXArray.zeros([width])
    _norm.wrappedValue = RMSNorm(dimensions: config.dimension, eps: epsilon)
    _output.wrappedValue = Linear(width, hidden, bias: false)
    super.init()
  }

  func callAsFunction(_ x: MLXArray, cache: MambaCache? = nil) -> MLXArray {
    let batch = x.dim(0)
    let count = x.dim(1)
    let history = config.kernel - 1
    let mask = cache?.makeMask(N: count)
    let projected = qkv(x)
    let valid = mask.map { MLX.where($0[.ellipsis, .newAxis], projected, 0) } ?? projected
    let previous =
      cache?[0]
      ?? MLXArray.zeros([batch, history, KimiK3Dimensions.projections * width], dtype: x.dtype)
    let rows = concatenated([previous, valid], axis: 1)
    if let cache {
      if let lengths = cache.currentLengths {
        let ends = clip(lengths, min: 0, max: count)
        let positions = ends[0..., .newAxis] + MLXArray(0..<history)
        cache[0] = takeAlong(rows, positions[.ellipsis, .newAxis], axis: 1)
      } else {
        cache[0] = contiguous(rows[0..., count..<(count + history), 0...])
      }
    }
    let shape = [batch, count, config.heads, config.dimension]
    let parts = silu(convolution.conv(rows)).split(parts: KimiK3Dimensions.projections, axis: -1)
    let delta = KeywiseGatedDelta(
      forget: forgetB(forgetA(x)).reshaped(shape),
      beta: beta(x),
      aLog: aLog,
      dtBias: dtBias,
      lowerBound: config.lowerBound)
    let (result, state) = delta(
      query: parts[0].reshaped(shape),
      key: parts[1].reshaped(shape),
      value: parts[KimiK3Dimensions.valueIndex].reshaped(shape),
      state: cache?[1],
      mask: mask)
    cache?[1] = state
    cache?.advance(count)
    if let cache { cache.offset += count }
    let gate: MLXArray
    if let fullGate {
      gate = fullGate(x)
    } else {
      gate = requiredKimiLayer(gateB)(requiredKimiLayer(gateA)(x))
    }
    let gated = norm(result) * sigmoid(gate.reshaped(shape))
    return output(gated.reshaped(batch, count, width))
  }
}
