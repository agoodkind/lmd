//
//  DotsOcrTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

final class DotsOcrTests: XCTestCase {
  func testRegisteredReaderUsesImagePatchesAndRejectsExtraMarkers() async throws {
    let metadata = """
      {"model_type":"dots_ocr","image_token_id":31,"vocab_size":32,"hidden_size":16,
       "intermediate_size":24,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
       "vision_config":{"embed_dim":8,"hidden_size":16,"intermediate_size":12,
       "num_hidden_layers":1,"num_attention_heads":2,"patch_size":4}}
      """
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let reader = try await withRandomState(MLXRandom.RandomState(seed: 73)) {
        try await VLMTypeRegistry.shared.createModel(
          configuration: Data(metadata.utf8), modelType: "dots_ocr")
      }
      func scores(_ pixels: MLXArray, tokens: [Int]) throws -> MLXArray {
        let page = LMInput(
          text: .init(tokens: MLXArray(tokens)),
          image: .init(pixels: pixels, frames: [THW(1, 2, 2)]))
        let result = try reader.prepare(
          page,
          cache: [],
          state: nil,
          prefill: PrefillParameters(stepSize: 4))
        guard case .logits(let output) = result else {
          throw VLMError.processing("Expected next-token scores for the page.")
        }
        return output.logits
      }
      let blank = MLXArray.zeros([4, 48], type: Float.self)
      let filled = MLXArray.ones([4, 48], type: Float.self)
      let reference = try scores(blank, tokens: [31, 1])
      let changed = try scores(filled, tokens: [31, 1])
      expect(reference.dim(-1)) == 32
      expect(allClose(reference, changed).item(Bool.self)) == false
      expect(try scores(blank, tokens: [31, 31])).to(throwError())
    }
  }
}
