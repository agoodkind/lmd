//
//  GGUFVisionProjector.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import MLX
import MLXNN

/// Inspect Qwen3-VL merger metadata and tensor headers before loading the weights.
public struct GGUFVisionProjector: Sendable {
  public let configuration: Data
  public let deepstackCount: Int
  public let processorConfiguration: Data
  public let decodedBufferSizes: [Int64]
  public let weightBytes: Int64

  private let parameters: [String: GGUFArchive.Tensor]
  private let firstPatch: GGUFArchive.Tensor
  private let secondPatch: GGUFArchive.Tensor

  public var float32Vision: Bool {
    // The encoder starts with the patch kernel's precision. MLX promotes mixed
    // FP16 and BF16 operands to FP32, including affine scales and biases.
    let precision = firstPatch.rowDtype
    return precision == .float32 || parameters.values.contains { $0.rowDtype != precision }
  }

  public init(url: URL, outputWidth: Int) throws {
    let archive = try GGUFArchive(url: url)
    let layout = try GGUFVisionLayout(
      metadata: archive.metadata,
      tensors: archive.tensors,
      outputWidth: outputWidth)
    configuration = layout.configuration
    deepstackCount = layout.deepstackCount
    processorConfiguration = layout.processorConfiguration
    firstPatch = layout.firstPatch
    secondPatch = layout.secondPatch
    parameters = layout.parameters
    let kernel = GGUFArchive.Tensor(
      shape: layout.kernelShape,
      storage: layout.firstPatch.storage,
      data: Data())
    let sizes = try GGUFBufferPlan(Array(layout.parameters.values) + [kernel])
    decodedBufferSizes = sizes.buffers
    weightBytes = sizes.bytes
  }

  /// Populate a standalone Qwen3VLVision.VisionModel.
  public func load(into model: Module) throws {
    func array(_ tensor: GGUFArchive.Tensor) throws -> MLXArray {
      let dtype: DType
      switch tensor.storage {
      case .f32: dtype = .float32
      case .f16: dtype = .float16
      case .bf16: dtype = .bfloat16
      default: throw GGUFError("Unsupported vision tensor precision \(tensor.storage).")
      }
      return MLXArray(tensor.data, tensor.shape, dtype: dtype)
    }

    var weights = [String: MLXArray]()
    var bits = [String: Int]()
    for (key, tensor) in parameters {
      let path = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
      if let width = try tensor.materialize(path: path, into: &weights) {
        bits[path] = width
      }
    }
    // llama.cpp splits the temporal axis. MLX Conv3d expects channels last.
    let planes = try stacked([array(firstPatch), array(secondPatch)], axis: 1)
    let channelAxis = 2
    let outputAxis = 4
    weights["patch_embed.proj.weight"] = contiguous(
      planes.movedAxis(source: channelAxis, destination: outputAxis))
    if !bits.isEmpty {
      // Preserve the learned .bias separately from the affine groups' .biases.
      quantize(model: model) { path, layer in
        guard layer is Linear, let width = bits[path] else { return nil }
        return (GGUFBlocks.groupSize, width, .affine)
      }
    }
    try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
    eval(model)
  }
}
