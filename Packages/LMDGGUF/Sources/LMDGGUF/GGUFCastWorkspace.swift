//
//  GGUFCastWorkspace.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

/// Temporary Float32 projection buffers for the current GGUF model.
public struct GGUFCastWorkspace: Sendable {
  public typealias Tensor = (shape: [Int], storage: GGUFStorage)

  public let float32Attention: Bool
  public let float32Output: Bool
  public let outputCastBufferSizes: [Int64]
  public let layerCastBufferSizes: [Int64]

  public init() {
    float32Attention = false
    float32Output = false
    outputCastBufferSizes = []
    layerCastBufferSizes = []
  }

  /// Inspect only shapes and encodings. Do not retain mapped tensor data.
  public init(
    architecture: String,
    layers: Int,
    float32Embedding: Bool,
    tensor: (String) -> Tensor?
  ) throws {
    // Residual additions preserve FP32 embedding rows even when the norm weights use FP16.
    float32Attention =
      float32Embedding
      || (0..<layers).allSatisfy { index in
        tensor("blk.\(index).attn_norm.weight")?.storage == .f32
      }
    layerCastBufferSizes = try Self.layerCasts(
      tensor,
      architecture: architecture,
      layers: layers,
      float32Embedding: float32Embedding)
    if float32Embedding || tensor("output_norm.weight")?.storage == .f32,
      let output = tensor("output.weight") ?? tensor("token_embd.weight")
    {
      float32Output = true
      outputCastBufferSizes = try Self.projectionCasts(output)
    } else {
      float32Output = false
      outputCastBufferSizes = []
    }
  }

  private static func layerCasts(
    _ tensor: (String) -> Tensor?,
    architecture: String,
    layers: Int,
    float32Embedding: Bool
  ) throws -> [Int64] {
    let attention = [
      "attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv_gate", "attn_qkv",
      "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha", "ssm_out",
    ]
    // Expert stacks use separate gather kernels. Only count dense and shared projections.
    let feedForward = [
      "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp", "ffn_gate_shexp",
      "ffn_up_shexp", "ffn_down_shexp",
    ]
    var buffers: [Int64] = []
    for index in 0..<layers {
      let prefix = "blk.\(index)."
      var projections: [String] = []
      if float32Embedding || tensor(prefix + "attn_norm.weight")?.storage == .f32 {
        projections += attention
      }
      if float32Embedding || tensor(prefix + "ffn_norm.weight")?.storage == .f32
        || tensor(prefix + "post_attention_norm.weight")?.storage == .f32
      {
        projections += feedForward
        // GGUF stores the shared expert gate as a vector. MLX binds it as one output row.
        if let gate = tensor(prefix + "ffn_gate_inp_shexp.weight"), gate.shape.count == 1 {
          let matrix = Tensor(
            shape: [1, gate.shape[0]], storage: gate.storage)
          buffers += try Self.projectionCasts(matrix)
        }
      } else if architecture == "qwen4exp" {
        // Qwen4 always converts the router input to FP32 before selecting experts.
        projections.append("ffn_gate_inp")
      }
      for name in projections {
        if let projection = tensor(prefix + name + ".weight") {
          buffers += try Self.projectionCasts(projection)
        }
      }
    }
    return buffers
  }

  private static func projectionCasts(_ tensor: Tensor) throws -> [Int64] {
    let matrixRank = 2
    let bytesPerElement = Int64(MemoryLayout<Float>.size)
    guard tensor.shape.count == matrixRank else { throw GGUFError("Expected a projection matrix.") }
    let (elements, overflow) = Int64(tensor.shape[0]).multipliedReportingOverflow(
      by: Int64(tensor.shape[1]))
    guard !overflow, elements <= Int64.max / bytesPerElement else {
      throw GGUFError("Projection size overflow.")
    }
    if tensor.storage.affineBits != nil {
      // QuantizedMatmul converts the scale and bias for each 32-element group.
      let group: Int64 = 32
      let bytes = elements / group * bytesPerElement
      return [bytes, bytes]
    }
    let bytes = elements * bytesPerElement
    return try tensor.storage.weightBytes(elements: elements) == bytes ? [] : [bytes]
  }
}
