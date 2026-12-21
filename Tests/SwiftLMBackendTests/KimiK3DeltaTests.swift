//
//  KimiK3DeltaTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Nimble
import XCTest

@testable import LMDModels

final class KimiK3DeltaTests: XCTestCase {
  private func layer(fullRank: Bool) throws -> KimiK3DeltaAttention {
    let json = """
      {"num_heads":1,"head_dim":2,"short_conv_kernel_size":2,
       "gate_lower_bound":\(fullRank ? "null" : "-4"),"use_full_rank_gate":\(fullRank)}
      """
    let config = try JSONDecoder().decode(KimiK3DeltaConfiguration.self, from: Data(json.utf8))
    return try KimiK3DeltaAttention(config, hidden: 2, epsilon: 1e-5)
  }

  private func fixture(_ layer: KimiK3DeltaAttention) -> [String: MLXArray] {
    Dictionary(
      uniqueKeysWithValues: layer.parameters().flattened().map { name, tensor in
        let weights = (0..<tensor.size).map { Float($0 % 7 - 3) / 8 }
        return (name, MLXArray(weights, tensor.shape))
      })
  }

  private func split(_ packed: [String: MLXArray]) throws -> [String: MLXArray] {
    var weights = packed
    let projection = try XCTUnwrap(weights.removeValue(forKey: "qkv_proj.weight"))
    let convolution = try XCTUnwrap(weights.removeValue(forKey: "qkv_conv.conv.weight"))
    for (index, prefix) in ["q", "k", "v"].enumerated() {
      let rows = (2 * index)..<(2 * index + 2)
      weights["\(prefix)_proj.weight"] = projection[rows]
      weights["\(prefix)_conv1d.weight"] = convolution[rows].transposed(0, 2, 1)
    }
    return weights
  }

  func testWholeChunkAndRollbackMatchPinnedPythonReference() throws {
    try Device.withDefaultDevice(.cpu) {
      let inputs = MLXArray([1.0, -0.5, 0.75, 0.25, -0.3, 0.1] as [Float], [1, 3, 2])
      let cases: [(Bool, ([Float], [Float]))] = [
        (
          false,
          (
            [0, 0, 0.07047430, 0.02302704, 0.04802014, 0.01576068],
            [0.002118346, 0.013550585, 0.0000722985, 0.0004774121]
          )
        ),
        (
          true,
          (
            [0, 0, 0.05513729, 0.01802758, 0.07069784, 0.02331584],
            [0.004068533, 0.016597938, 0.0000508955, 0.0008858998]
          )
        ),
      ]
      for (fullRank, (expectedOutput, expectedMatrix)) in cases {
        let model = try layer(fullRank: fullRank)
        let splitWeights = try split(fixture(model))
        let weights = try model.checkpointWeights(splitWeights)
        try model.update(parameters: .unflattened(weights), verify: .all)
        let whole = MambaCache()
        let computed = model(inputs, cache: whole)
        expect(
          allClose(computed, MLXArray(expectedOutput, [1, 3, 2]), atol: 1e-6)
            .item(Bool.self)) == true
        let matrix = try XCTUnwrap(whole[1])
        expect(matrix.dtype) == .float32
        expect(
          allClose(matrix, MLXArray(expectedMatrix, [1, 1, 2, 2]), atol: 1e-6)
            .item(Bool.self)) == true
        let incremental = MambaCache()
        let prefix = model(inputs[0..., 0..<2], cache: incremental)
        incremental.checkpoint()
        let rejected = model(MLXArray([2.0, -1] as [Float], [1, 1, 2]), cache: incremental)
        eval(rejected, incremental)
        expect(incremental.trim(1)) == 1
        expect(incremental.offset) == 2
        let tail = model(inputs[0..., 2..<3], cache: incremental)
        expect(incremental.offset) == 3
        expect(
          allClose(concatenated([prefix, tail], axis: 1), computed, atol: 1e-6)
            .item(Bool.self)) == true
        expect(
          allClose(try XCTUnwrap(incremental[0]), try XCTUnwrap(whole[0]), atol: 1e-6)
            .item(Bool.self)) == true
        expect(allClose(try XCTUnwrap(incremental[1]), matrix, atol: 1e-6).item(Bool.self)) == true
      }
    }
  }

  func testLayoutRejectsIncompleteAndMismatchedCheckpointTensors() throws {
    let model = try layer(fullRank: true)
    var missing = fixture(model)
    missing.removeValue(forKey: "g_proj.weight")
    expect(try model.checkpointWeights(missing)).to(throwError())
    var badConvolution = fixture(model)
    badConvolution["qkv_conv.conv.weight"] = MLXArray.zeros([6, 1, 2])
    expect(try model.checkpointWeights(badConvolution)).to(throwError())
    var incomplete = try split(fixture(model))
    incomplete.removeValue(forKey: "k_proj.weight")
    expect(try model.checkpointWeights(incomplete)).to(throwError())
  }
}
