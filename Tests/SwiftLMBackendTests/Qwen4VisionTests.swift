//
//  Qwen4VisionTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import CoreMedia
import Foundation
import LMDModels
import LMDServing
import MLX
import MLXLMCommon
import MLXVLM
import Nimble
import XCTest

@testable import SwiftLM

final class Qwen4VisionTests: XCTestCase {
  func testVideoKeepsSampleTimesAndUsesQwenImagePixels() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let settings = """
        {"image_processor_type":"Qwen2VLImageProcessorFast",
         "image_mean":[0.5,0.4,0.3],"image_std":[0.1,0.2,0.3],
         "patch_size":2,"merge_size":2,"temporal_patch_size":2,"min_pixels":16,"max_pixels":16}
        """
      let data = Data(settings.utf8)
      let tokenizer = VideoTokens()
      let processor = try await VLMProcessorTypeRegistry.shared.createModel(
        configuration: data, processorType: "Qwen4VLProcessor", tokenizer: tokenizer)
      let frames = [1, 2, 7].map { second in
        let color = CIColor(red: CGFloat(second) / 8, green: 0.4, blue: 0.7)
        let image = CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 8, height: 8))
        return UserInput.VideoFrame(
          image: .ciImage(image), timeStamp: CMTime(value: Int64(second), timescale: 1))
      }
      let input = UserInput(chat: [.user("watch", videos: [.frames(frames)])])
      let result = try await processor.prepare(input: input)
      let video = try XCTUnwrap(result.video)
      let config = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: data)
      let reference = Qwen3VLProcessor(config, tokenizer: tokenizer)
      let (pixels, _) = try reference.preprocess(
        images: frames.map { try $0.image.asCIImage() }, processing: input.processing)
      expect(video.frames?.map(\.t)) == [1, 1]
      expect(video.pixels.shape) == pixels.shape
      expect(arrayEqual(video.pixels, pixels).item(Bool.self)) == true
      expect(result.text.tokens.asArray(Int.self)) == [3, 0, 1, 2, 4, 0, 1, 2]
    }
  }

  private struct VideoTokens: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    let vocabulary = [
      "<|vision_start|>", "<|video_pad|>", "<|vision_end|>", "<1.5 seconds>", "<7.0 seconds>",
    ]

    func convertTokenToId(_ token: String) -> Int? { vocabulary.firstIndex(of: token) }
    func convertIdToToken(_ id: Int) -> String? { vocabulary[id] }
    func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
      [text].compactMap(convertTokenToId)
    }
    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
      tokenIds.compactMap(convertIdToToken).joined()
    }
    func applyChatTemplate(
      messages: [MLXLMCommon.Message],
      tools _: [MLXLMCommon.ToolSpec]?,
      additionalContext _: MLXLMCommon.Message?
    ) throws -> [Int] {
      guard let parts = messages.first?["content"] as? [[String: String]],
        parts.first?["type"] == "video"
      else { throw MLXLMCommon.TokenizerError.missingChatTemplate }
      return [0, 1, 2]
    }
  }

  func testQwen4LoadsTextAndFlattenedVisionWeights() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let flashNext =
        Qwen4Fixture.metadata
        .replacingOccurrences(of: "qwen4_moe", with: "qwen4_exp")
        .replacingOccurrences(
          of: #""image_token_id":60"#,
          with: #""image_token_id":60,"architectures":["Qwen4ExpForConditionalGeneration"]"#)
      for (type, config) in [("qwen4_exp", flashNext), ("qwen4_moe", Qwen4Fixture.metadata)] {
        try await checkFlattenedWeights(type: type, config: config)
      }
    }
  }

  private func checkFlattenedWeights(type: String, config: String) async throws {
    let model = try await VLMTypeRegistry.shared.createModel(
      configuration: Data(config.utf8), modelType: type)
    let embeddings = MLXArray.ones([64, 32])
    let patches = MLXArray(0..<(16 * 24)).reshaped(16, 24).asType(.float32)
    let weights = [
      "model.language_model.embed_tokens.weight": embeddings,
      "model.visual.patch_embed.proj.weight": patches,
    ]
    let checkpoint = try model.prepareCheckpoint(.init(weights: weights))
    try model.update(
      parameters: .unflattened(checkpoint.weights), verify: [.noUnusedKeys, .shapeMismatch])
    let loaded = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    let text = try XCTUnwrap(loaded["model.embed_tokens.weight"])
    let vision = try XCTUnwrap(loaded["vision_tower.patch_embed.proj.weight"])
    let expected = patches.reshaped(16, 3, 2, 2, 2).transposed(0, 2, 3, 4, 1)
    expect(arrayEqual(text, embeddings).item(Bool.self)) == true
    expect(arrayEqual(vision, expected).item(Bool.self)) == true
  }

  func testRegisteredModelUsesImageFeatures() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let model = try await withRandomState(MLXRandom.RandomState(seed: 19)) {
        try await VLMTypeRegistry.shared.createModel(
          configuration: Data(Qwen4Fixture.metadata.utf8), modelType: "qwen4_moe")
      }
      func scores(_ pixels: MLXArray) throws -> MLXArray {
        let input = LMInput(
          text: .init(tokens: MLXArray([1, 62, 60, 63, 2])),
          image: .init(pixels: pixels, frames: [THW(1, 2, 2)]))
        let result = try model.prepare(
          input,
          cache: model.newCache(parameters: nil),
          state: nil,
          prefill: PrefillParameters(stepSize: 16))
        guard case .logits(let output) = result else {
          throw VLMError.processing("Expected Qwen4 image logits.")
        }
        return output.logits
      }
      let blank = try scores(.zeros([4, 24], type: Float.self))
      let filled = try scores(.ones([4, 24], type: Float.self))
      expect(blank.dim(-1)) == 64
      expect(allClose(blank, filled).item(Bool.self)) == false
    }
  }

  func testTextTurnsReuseThePromptAndMediaRequestsDoNot() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.register()
      let container = try await Qwen4Fixture.container()
      // Long turns fill more indexer blocks than one attention query can select.
      let question = (0..<40).map { 8 + $0 * 13 % 50 }
      let first = [7] + question + [7, 5]
      let second = first + [6, 8, 7] + question.reversed() + [7, 5]
      let boundary = question.count + 1
      let store = PromptCache()
      let cold = try await self.prefill(first, container: container, store: store)
      expect(cold.reused) == 0
      let cached = try await self.prefill(second, container: container, store: store)
      let fresh = try await self.prefill(second, container: container, store: PromptCache())
      expect(cached.reused) == boundary
      expect(fresh.reused) == 0
      expect(cached.logits) == fresh.logits
      expect(cached.logits) != cold.logits

      // An edited second turn resumes from the checkpoint at the end of the first turn.
      let edited = first + [11, 7, 5]
      let resumed = try await self.prefill(edited, container: container, store: store)
      let control = try await self.prefill(edited, container: container, store: PromptCache())
      expect(resumed.reused) == boundary
      expect(resumed.logits) == control.logits

      let image = LMInput.ProcessedImage(
        pixels: .ones([4, 24], type: Float.self), frames: [THW(1, 2, 2)])
      let media = try await self.prefill(
        first + [62, 60, 63, 7, 5], container: container, store: store, image: image)
      expect(media.reused) == 0
      let other = try await self.prefill([7, 11, 12, 7, 5], container: container, store: store)
      expect(other.reused) == 0
    }
  }

  private func prefill(
    _ tokens: [Int],
    container: ModelContainer,
    store: PromptCache,
    image: LMInput.ProcessedImage? = nil
  ) async throws -> (reused: Int, logits: [Float]) {
    let server = try MLXServer.parse(["--model", "fixture/qwen4"])
    let ids = MLXArray(tokens.map(Int32.init), [1, tokens.count])
    let request = CachedGeneration(
      container: container,
      config: await server.serverConfig(loadedAsVision: true, mtpDrafter: nil),
      params: GenerateParameters(temperature: 0),
      lmInput: LMInput(text: .init(tokens: ids), image: image),
      promptTokens: tokens,
      promptCache: store,
      cacheScope: await store.scope(for: nil),
      slot: GenerationSlot(semaphore: AsyncSemaphore(limit: 1)),
      coreMLPrefill: nil,
      draftModelRef: nil,
      numDraftTokens: 0)
    return try await container.perform(nonSendable: request) { context, request in
      let prompt = try await RestoredPrompt(request: request, context: context)
      let input = try await prompt.preparePrefix { segment in
        _ = try TokenIterator(
          input: segment,
          model: context.model,
          cache: prompt.cache,
          state: prompt.state,
          parameters: prompt.parameters)
      }
      let result = try context.model.prepare(
        input, cache: prompt.cache, state: prompt.state, prefill: PrefillParameters())
      let logits: MLXArray
      switch result {
      case .logits(let output): logits = output.logits
      case .tokens(let text):
        logits =
          context.model(text[text: .newAxis], cache: prompt.cache, state: prompt.state).logits
      }
      return (prompt.prefix, logits[0, -1].asType(.float32).asArray(Float.self))
    }
  }
}
