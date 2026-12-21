//
//  TurboQuantSnapshotTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import LMDServing
import MLX
import MLXLMCommon
import Nimble
import XCTest

final class TurboQuantSnapshotTests: XCTestCase {
  func testPromptAndCacheRestoreAgreeOnPackedPrecisionAndShape() throws {
    try Device.withDefaultDevice(.cpu) {
      let metadata = ["3", "8", "mse8", "8", "42", "16"]
      let words = MLXArray.zeros([1, 2, 3, 4], type: UInt32.self)
      let norms = MLXArray.ones([1, 2, 3], type: Float.self)
      let state = [words, norms, words, norms]
      let restored = try TurboQuantKVCache.restore(state: state, metaState: metadata)
      let encoding = try XCTUnwrap(CompressedPromptLayer(restored))
      expect(restored.offset) == 3
      expect(restored.metaState) == metadata
      expect(encoding.accepts(state, metadata: metadata, length: 3)) == true

      let truncated = [words, norms, words, MLXArray.ones([1, 2, 2], type: Float.self)]
      expect(encoding.accepts(truncated, metadata: metadata, length: 3)) == false
      expect(try TurboQuantKVCache.restore(state: truncated, metaState: metadata)).to(throwError())

      let affine = ["3", "8", "8", "8", "42", "16"]
      expect(encoding.accepts(state, metadata: affine, length: 3)) == false
      expect(try TurboQuantKVCache.restore(state: state, metaState: affine)).to(throwError())
    }
  }

  func testPromptAdmissionRejectsRowsWiderThanTheRestoreLimit() throws {
    try Device.withDefaultDevice(.cpu) {
      let layer = TurboQuantKVCache(bits: 8, mseEightBitKeys: true)
      let encoding = try XCTUnwrap(CompressedPromptLayer(layer))
      let norms = MLXArray.ones([1, 1, 1], type: Float.self)
      for width in [1_024, 1_025] {
        let wordCount = (width + 3) / 4
        let words = MLXArray.zeros([1, 1, 1, wordCount], type: UInt32.self)
        let state = [words, norms, words, norms]
        let metadata = ["1", "8", "mse8", "8", "42", String(width)]
        let accepted = encoding.accepts(state, metadata: metadata, length: 1)
        expect(accepted) == (width == 1_024)
      }
    }
  }

  func testAffineRestoreInfersGroupSizeFromTheSavedScales() throws {
    try Device.withDefaultDevice(.cpu) {
      let keys = MLXArray.zeros([1, 1, 2, 16], type: UInt32.self)
      let scales = MLXArray.ones([1, 1, 2, 2], type: Float.self)
      let values = MLXArray.zeros([1, 1, 2, 8], type: UInt32.self)
      let norms = MLXArray.ones([1, 1, 2], type: Float.self)
      let restored = try TurboQuantKVCache.restore(
        state: [keys, scales, scales, values, norms], metaState: ["2", "4", "8", "4", "7", "64"])
      let layer = try XCTUnwrap(restored as? TurboQuantKVCache)
      expect(layer.keyGroupSize) == 32
      expect(layer.offset) == 2
    }
  }
}
