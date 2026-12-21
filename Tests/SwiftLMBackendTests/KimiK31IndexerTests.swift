//
//  KimiK31IndexerTests.swift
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

final class KimiK31IndexerTests: XCTestCase {
  private func attention() throws -> KimiK3MLAAttention {
    let json = """
      {"hidden_size":4,"num_attention_heads":2,"q_lora_rank":3,"kv_lora_rank":3,
       "qk_nope_head_dim":2,"qk_rope_head_dim":1,"v_head_dim":2,"mla_use_output_gate":true,
       "dsa_layers":[2],"index_num_heads":2,"index_head_dim":3,"index_topk":2}
      """
    let bytes = Data(json.utf8)
    let decoder = JSONDecoder()
    let latent = try decoder.decode(KimiK3MLAConfiguration.self, from: bytes)
    let indexer = try decoder.decode(KimiK31IndexerConfiguration.self, from: bytes)
    return try KimiK3MLAAttention(latent, indexer: indexer)
  }

  private func configuredAttention() throws -> KimiK3MLAAttention {
    let layer = try attention()
    let weights = Dictionary(
      uniqueKeysWithValues: layer.parameters().flattened().map { key, tensor in
        let bias = key == "indexer.weights_proj.weight" ? 1 : -3
        let values = (0..<tensor.size).map { Float($0 % 7 + bias) / 8 }
        return (key, MLXArray(values, tensor.shape))
      })
    try layer.update(parameters: .unflattened(weights), verify: .all)
    return layer
  }

  func testIndexedCausalPrefillAndRollbackMatchPinnedPython() throws {
    try Device.withDefaultDevice(.cpu) {
      let layer = try configuredAttention()
      let input = MLXArray(
        [
          1.0, -0.5, 0.75, 0.25, -0.3, 0.1, 0.2, 0.4,
          0.6, -0.2, 0.5, -0.1, -0.7, 0.2, 0.1, 0.9,
        ] as [Float],
        [1, 4, 4])
      let expected = MLXArray(
        [
          0.011067264, 0.043539964, 0.013900201, -0.054779470,
          0.007539652, 0.009286400, 0.005882215, -0.015250567,
          0.002244847, 0.007848441, 0.002151464, -0.011186305,
          0.001953853, -0.035089899, -0.005853646, 0.040967863,
        ] as [Float],
        [1, 4, 4])
      let indexer = try XCTUnwrap(layer.indexer)
      let query = try XCTUnwrap(layer.queryA)
      let norm = try XCTUnwrap(layer.queryNorm)
      let mask = createCausalMask(n: 4, offset: 0)
      let selected = try XCTUnwrap(
        indexer(input, queryStates: norm(query(input)), mask: mask, cache: nil))
      expect(selected[0, 0, 3].asArray(Int.self).sorted()) == [1, 3]

      let wholeCache = try XCTUnwrap(layer.makeCache() as? CacheList)
      let whole = layer(input, cache: wholeCache)
      expect(allClose(whole, expected, atol: 1e-6).item(Bool.self)) == true
      expect(wholeCache.offset) == 4
      expect(wholeCache[0].offset) == 4
      expect(wholeCache[1].offset) == 4

      let continued = try XCTUnwrap(layer.makeCache() as? CacheList)
      let prefix = layer(input[0..., 0..<2], cache: continued)
      let rejected = layer(
        MLXArray([0.9, 1, -1, 0.2] as [Float], [1, 1, 4]), cache: continued)
      eval(rejected, continued)
      expect(continued.trim(1)) == 1
      expect(continued.offset) == 2
      expect(continued[0].offset) == 2
      expect(continued[1].offset) == 2
      let middle = layer(input[0..., 2..<3], cache: continued)
      let tail = layer(input[0..., 3..<4], cache: continued)
      expect(
        allClose(concatenated([prefix, middle, tail], axis: 1), expected, atol: 1e-6)
          .item(Bool.self)) == true
      expect(continued.offset) == 4
      expect(continued[0].offset) == 4
      expect(continued[1].offset) == 4
      let indexed = try XCTUnwrap(continued[1].state.first)
      let fullIndexed = try XCTUnwrap(wholeCache[1].state.first)
      expect(allClose(indexed, fullIndexed, atol: 1e-6).item(Bool.self)) == true
    }
  }
}
