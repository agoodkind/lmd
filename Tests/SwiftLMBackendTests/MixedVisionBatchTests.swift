//
//  MixedVisionBatchTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

@testable import SwiftLM

final class MixedVisionBatchTests: XCTestCase {
  private static let prefillStep = 32
  private static let firstDecodedToken = 10
  private static let tolerance = 1e-5
  private static let patchSize = 3 * 2 * 16 * 16
  private static let imagePatches = 16
  private static let videoPatches = 32

  func testImageVideoAndTextRowsMatchSerialDecoding() throws {
    try Device.withDefaultDevice(.cpu) {
      for type in ["qwen2_5_vl", "qwen3_vl"] {
        let target = try model(type)
        let prompts = inputs()
        let caches = try prompts.map { _ in try target.newCache(parameters: nil) }
        let states = try zip(prompts, caches).map { prompt, cache in
          let result = try target.prepare(
            prompt, cache: cache, state: nil, prefill: .init(stepSize: Self.prefillStep))
          guard case .logits(let output) = result else {
            throw VLMError.processing("Expected vision prompt logits.")
          }
          return output.state
        }
        let serial = caches.map { cache in cache.map { $0.copy() } }
        let tokens = prompts.indices.map { [Self.firstDecodedToken + $0] }
        let scores = ContinuousBatcher.evaluate(
          model: target, inputs: tokens, caches: caches, states: states)
        expect(scores.count) == prompts.count
        for row in prompts.indices {
          let input = LMInput.Text(tokens: MLXArray(tokens[row], [1, 1]))
          let output = target.nextTokenLogits(input, cache: serial[row], state: states[row])
          let reference = output.logits[0..., -1, 0...]
          let matches = allClose(scores[row], reference, atol: Self.tolerance).item(Bool.self)
          expect(matches).to(beTrue(), description: "\(type) row \(row)")
          expect(caches[row].map(\.offset)) == serial[row].map(\.offset)
        }
      }
    }
  }

  private func model(_ type: String) throws -> any BatchedVisionDecoder {
    let file = URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .appendingPathComponent("Fixtures/batched-vision.json")
    let template = try String(contentsOf: file, encoding: .utf8)
    let data = Data(template.replacingOccurrences(of: "MODEL_TYPE", with: type).utf8)
    let decoder = JSONDecoder()
    if type == "qwen2_5_vl" {
      let config = try decoder.decode(Qwen25VLConfiguration.self, from: data)
      return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen25VL(config) }
    }
    let config = try decoder.decode(Qwen3VLConfiguration.self, from: data)
    return withRandomState(MLXRandom.RandomState(seed: 1)) { Qwen3VL(config) }
  }

  private func inputs() -> [LMInput] {
    withRandomState(MLXRandom.RandomState(seed: 9)) {
      let pixels = MLXRandom.normal([Self.imagePatches, Self.patchSize])
      let image = LMInput.Text(tokens: MLXArray([1, 502, 500, 500, 500, 500, 503, 3], [1, 8]))
      let videoTokens = [1, 2, 502] + Array(repeating: 501, count: 8) + [503, 3]
      let video = LMInput.Text(tokens: MLXArray(videoTokens, [1, videoTokens.count]))
      let clip = MLXRandom.normal([Self.videoPatches, Self.patchSize])
      return [
        LMInput(text: image, image: .init(pixels: pixels, frames: [THW(1, 4, 4)])),
        LMInput(text: image, image: .init(pixels: -pixels, frames: [THW(1, 4, 4)])),
        LMInput(text: video, video: .init(pixels: clip, frames: [THW(2, 4, 4)])),
        LMInput(tokens: MLXArray([1, 2, 3], [1, 3])),
      ]
    }
  }
}
