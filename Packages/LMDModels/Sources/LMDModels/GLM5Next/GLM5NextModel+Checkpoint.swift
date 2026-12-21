//
//  GLM5NextModel+Checkpoint.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

extension GLM5NextModel {
  public func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    let settings = model.config
    var converted = try checkpoint.mapNames { key in
      var name = key
      if name.hasPrefix("model.language_model.") {
        name = "model." + name.dropFirst("model.language_model.".count)
      }
      return name.replacingOccurrences(of: ".hc_attn_", with: ".attn_hc.")
        .replacingOccurrences(of: ".hc_ffn_", with: ".ffn_hc.")
    }

    for layer in 0..<settings.layers {
      let prefix = "model.layers.\(layer)"
      let path = prefix + ".self_attn"
      if settings.layerTypes[layer] == "linear_attention" {
        try combineConvolution(&converted.weights, path: path)
      } else {
        try splitLatentProjection(&converted.weights, path: path)
      }
      if layer >= settings.denseLayers {
        try restoreRouter(&converted.weights, path: prefix + ".mlp.gate")
        try stackExperts(&converted.weights, path: prefix + ".mlp")
      }
    }

    for name in converted.weights.keys {
      if name.hasSuffix(".scales") {
        let path = String(name.dropLast(".scales".count))
        guard converted.perLayerQuantization?.quantization(layer: path)?.mode == .affine,
          !path.hasSuffix(".embed_q"), !path.hasSuffix(".unembed_out"),
          !path.hasSuffix(".conv1d")
        else {
          throw ModelFactoryError.invalidConfiguration(
            "Use affine GLM-5 Next linear projections and floating latent factors at \(path)."
          )
        }
      }
      if name.contains(".attn_hc.") || name.contains(".ffn_hc.") || name.hasSuffix(".A_log")
        || name.hasSuffix(".dt_bias") || name.hasSuffix(".e_score_correction_bias")
        || name.hasSuffix(".mlp.gate.weight")
      {
        guard let value = converted.weights[name], value.dtype.isFloatingPoint else {
          throw ModelFactoryError.invalidConfiguration(
            "Expected floating GLM-5 Next values at \(name).")
        }
        converted.weights[name] = value.asType(.float32)
      }
    }
    return try DeepseekV4Model.validate(converted, for: self, experts: settings.experts)
  }

  private func combineConvolution(_ weights: inout [String: MLXArray], path: String) throws {
    let linear = model.config.linear
    let projections = 3
    let channelAxis = 2
    let width = linear.heads * linear.dimension
    let name = path + ".conv1d.weight"
    func normalized(_ tensor: MLXArray, channels: Int) throws -> MLXArray {
      if tensor.shape == [channels, linear.kernel, 1] { return tensor }
      guard tensor.shape == [channels, 1, linear.kernel] else {
        throw ModelFactoryError.invalidConfiguration(
          "Check GLM-5 Next convolution dimensions at \(name).")
      }
      return tensor.swappedAxes(1, channelAxis)
    }

    if let fused = weights[name] {
      weights[name] = try normalized(fused, channels: width * projections)
      return
    }
    var parts: [MLXArray] = []
    for part in ["q", "k", "v"] {
      let source = path + "." + part + "_conv1d.weight"
      guard let tensor = weights.removeValue(forKey: source), tensor.dtype.isFloatingPoint,
        parts.first == nil || parts.first?.dtype == tensor.dtype
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the GLM-5 Next convolution at \(source).")
      }
      parts.append(try normalized(tensor, channels: width))
    }
    weights[name] = concatenated(parts, axis: 0)
  }

  private func splitLatentProjection(_ weights: inout [String: MLXArray], path: String) throws {
    let settings = model.config
    let name = path + ".kv_b_proj.weight"
    guard let value = weights.removeValue(forKey: name) else { return }
    let query = path + ".embed_q.weight"
    let output = path + ".unembed_out.weight"
    let width = settings.keyDim + settings.valueDim
    guard value.dtype.isFloatingPoint,
      value.shape == [settings.heads * width, settings.latentRank],
      weights[query] == nil, weights[output] == nil
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use the converted floating GLM-5 Next projection \(name).")
    }
    let latentAxis = -2
    let matrix = value.reshaped(settings.heads, width, settings.latentRank)
    weights[query] = contiguous(matrix[0..., ..<settings.keyDim, 0...].swappedAxes(-1, latentAxis))
    weights[output] = contiguous(matrix[0..., settings.keyDim..., 0...])
  }

  private func restoreRouter(_ weights: inout [String: MLXArray], path: String) throws {
    guard let scales = weights.removeValue(forKey: path + ".scales") else { return }
    let settings = model.config
    let key = path + ".weight"
    let matrixRank = 2
    guard let packed = weights[key], packed.ndim == matrixRank, packed.dim(0) == settings.experts,
      packed.dtype == .uint32, scales.ndim == matrixRank, scales.dim(0) == settings.experts,
      scales.dtype.isFloatingPoint, scales.dim(1) > 0,
      let biases = weights.removeValue(forKey: path + ".biases"),
      biases.shape == scales.shape, biases.dtype == scales.dtype,
      settings.hiddenSize.isMultiple(of: scales.dim(1)),
      (packed.dim(1) * UInt32.bitWidth).isMultiple(of: settings.hiddenSize)
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Malformed affine GLM-5 Next router \(path).")
    }
    let group = settings.hiddenSize / scales.dim(1)
    let bits = packed.dim(1) * UInt32.bitWidth / settings.hiddenSize
    let maximumGroup = 128
    let minimumBits = 2
    let maximumBits = 6
    guard [UInt32.bitWidth, UInt64.bitWidth, maximumGroup].contains(group),
      (minimumBits...maximumBits).contains(bits) || bits == UInt8.bitWidth
    else {
      throw ModelFactoryError.invalidConfiguration("Unsupported router packing for \(path).")
    }
    weights[key] = dequantized(
      packed, scales: scales, biases: biases, groupSize: group, bits: bits, mode: .affine
    ).asType(.float32)
  }

  private func stackExperts(_ weights: inout [String: MLXArray], path: String) throws {
    let matrixRank = 2
    for projection in ["gate_proj", "up_proj", "down_proj"] {
      for part in ["weight", "scales", "biases"] {
        let suffix = "." + projection + "." + part
        let destination = path + ".switch_mlp" + suffix
        guard weights[path + ".experts.0" + suffix] != nil else { continue }
        guard weights[destination] == nil else {
          throw ModelFactoryError.invalidConfiguration(
            "Duplicate GLM-5 Next tensor \(destination).")
        }
        var rows: [MLXArray] = []
        for expert in 0..<model.config.experts {
          let key = path + ".experts.\(expert)" + suffix
          guard let tensor = weights.removeValue(forKey: key), tensor.ndim == matrixRank,
            rows.first.map({ $0.shape == tensor.shape && $0.dtype == tensor.dtype })
              ?? true
          else {
            throw ModelFactoryError.invalidConfiguration(
              "Check GLM-5 Next expert tensor \(key).")
          }
          rows.append(tensor)
        }
        weights[destination] = stacked(rows)
      }
    }
  }
}
