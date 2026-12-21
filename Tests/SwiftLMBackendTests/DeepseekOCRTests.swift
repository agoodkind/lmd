//
//  DeepseekOCRTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXHuggingFace
import MLXNN
import MLXVLM
import Nimble
import Tokenizers
import XCTest

@testable import LMDModels
@testable import MLXLMCommon

final class DeepseekOCRTests: XCTestCase {
  private let configuration = """
    {"model_type":"deepseekocr","architectures":["DeepseekOCRForCausalLM"],
     "tile_tag":"2D","global_view_pos":"head","image_token_index":500,
     "bos_token_id":0,"eos_token_id":1,"candidate_resolutions":[[128,128]],
     "language_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":2,"intermediate_size":32,"vocab_size":512,"bos_token_id":0,
       "eos_token_id":1,"max_position_embeddings":512,"first_k_dense_replace":1,
       "n_routed_experts":4,"n_shared_experts":1,"num_experts_per_tok":2,
       "moe_intermediate_size":8,"topk_method":"greedy","use_mla":false,
       "kv_lora_rank":null,"q_lora_rank":null,"qk_rope_head_dim":0,"qk_nope_head_dim":0,"v_head_dim":0},
     "vision_config":{"model_type":"vision","model_name":"deeplip_b_l","image_size":128,
       "width":{"sam_vit_b":{"width":8,"layers":2,"heads":2,"window_size":4,"prompt_embed_dim":8,
         "global_attn_indexes":[1],"downsample_channels":[8,8]},
         "clip-l-14-224":{"width":8,"layers":1,"heads":2,"image_size":28,"patch_size":14}}},
     "projector_config":{"projector_type":"linear","input_dim":16,"n_embed":16}}
    """
  private let processor = """
    {"processor_class":"DeepseekVLV2Processor","candidate_resolutions":[[128,128]],
     "image_token":"<image>","patch_size":16,"downsample_ratio":4,"normalize":true,
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
    """

  private struct Tokens: MLXLMCommon.Tokenizer, TokenizerLoader {
    let bosToken: String? = "<bos>"
    let eosToken: String? = "<eos>"
    let unknownToken: String? = nil
    var image = 500
    var codes: [String: Int] { ["<bos>": 0, "<eos>": 1, "<image>": image, "<|user|>": 504] }

    func load(from _: URL) -> any MLXLMCommon.Tokenizer { self }
    func convertTokenToId(_ token: String) -> Int? { codes[token] }
    func convertIdToToken(_ id: Int) -> String? { codes.first { $0.value == id }?.key }
    func encode(text: String, addSpecialTokens _: Bool) -> [Int] {
      if let id = codes[text] { return [id] }
      return text.utf8.map(Int.init)
    }
    func decode(tokenIds: [Int], skipSpecialTokens _: Bool) -> String {
      tokenIds.compactMap(convertIdToToken).joined()
    }
    func applyChatTemplate(
      messages _: [[String: any Sendable]],
      tools _: [[String: any Sendable]]?,
      additionalContext _: [String: any Sendable]?
    ) throws -> [Int] {
      throw MLXLMCommon.TokenizerError.missingChatTemplate
    }
  }

  private func page(_ width: Int = 96, red: CGFloat = 0.1) -> UserInput.Image {
    .ciImage(
      CIImage(color: CIColor(red: red, green: 0.5, blue: 0.9))
        .cropped(to: CGRect(x: 0, y: 0, width: CGFloat(width), height: 64)))
  }

  private func model() throws -> DeepseekOCR {
    let config = try JSONDecoder().decode(
      DeepseekOCRConfiguration.self, from: Data(configuration.utf8))
    return withRandomState(MLXRandom.RandomState(seed: 71)) { DeepseekOCR(config) }
  }

  private func unlimitedBaseFixture(
    from model: DeepseekOCR, destination directory: URL
  ) throws -> URL {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let modelJSON =
      configuration
      .replacingOccurrences(
        of: #""model_type":"deepseekocr""#,
        with: #""model_type":"unlimited_ocr","sliding_window":4"#
      )
      .replacingOccurrences(of: "DeepseekOCRForCausalLM", with: "UnlimitedOCRForCausalLM")
      .replacingOccurrences(
        of: #""v_head_dim":0"#, with: #""v_head_dim":8,"sliding_window_size":4"#)
    let processorJSON = processor.replacingOccurrences(
      of: #""processor_class":"DeepseekVLV2Processor""#,
      with:
        #""processor_class":"UnlimitedOcrProcessor","sft_format":"unlimitedocr","#
        + #""add_special_token":false,"mask_prompt":false,"pad_token":"<pad>""#
    )
    let cropMetadata =
      #""crop_to_patches":true,"min_patches":2,"max_patches":2,"tile_size":64,"#
    let images = """
      {"image_processor_type":"UnlimitedOcrImageProcessor","do_convert_rgb":true,
       "do_resize":true,"resample":3,"do_rescale":true,"rescale_factor":0.00392156862745098,
       "do_normalize":true,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
       \(cropMetadata)"background_color":[127,127,127],"size":{"height":128,"width":128}}
      """
    for (name, content) in [
      ("config.json", modelJSON), ("processor_config.json", processorJSON),
      ("preprocessor_config.json", images),
    ] {
      try Data(content.utf8).write(to: directory.appendingPathComponent(name))
    }
    try writeUnlimitedTokenizer(to: directory)

    var raw: [String: MLXArray] = [:]
    for (name, tensor) in model.parameters().flattened() {
      if name.hasPrefix("language_model.") {
        let original = String(name.dropFirst("language_model.".count))
        if let experts = original.range(of: "switch_mlp.") {
          for index in 0..<tensor.dim(0) {
            let prefix = original[..<experts.lowerBound]
            let suffix = original[experts.upperBound...]
            let path = "\(prefix)experts.\(index).\(suffix)"
            raw[path] = tensor[index]
          }
        } else {
          raw[original] = tensor
        }
      } else {
        let path = name == "view_separator" ? "view_seperator" : name
        raw["model." + path] =
          tensor.ndim == 4 && name.hasSuffix(".weight")
          ? tensor.transposed(0, 3, 1, 2) : tensor
      }
    }
    try save(arrays: raw, url: directory.appendingPathComponent("model.safetensors"))
    return directory
  }

  private func writeUnlimitedTokenizer(to directory: URL) throws {
    let tokens = ["<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, "<image>": 500]
    var vocab = tokens.merging(["R": 82, "e": 101, "a": 97, "d": 100, ".": 46]) { _, value in
      value
    }
    let occupied = Set(vocab.values)
    for index in 0..<512 where !occupied.contains(index) {
      vocab["<unused_\(index)>"] = index
    }
    try OCRFixture.tokenizer(special: tokens, vocabulary: vocab, directory: directory)
    let settings = """
      {"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<bos>","eos_token":"<eos>",
       "unk_token":"<unk>","pad_token":"<pad>"}
      """
    try Data(settings.utf8).write(to: directory.appendingPathComponent("tokenizer_config.json"))
  }

  func testExportUnlimitedOCRBaseBrokerFixture() async throws {
    await LMDModelTypes.registerDeepseekOCR()
    let environment = ProcessInfo.processInfo.environment
    guard
      let output = environment["LMD_UNLIMITED_OCR_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_UNLIMITED_OCR_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_UNLIMITED_OCR_FIXTURE_DIR to export the broker fixture.") }
    try await Device.withDefaultDevice(.cpu) {
      let root = URL(fileURLWithPath: output, isDirectory: true)
      let modelID = "unlimited-ocr-base-fixture"
      let directory = try unlimitedBaseFixture(
        from: model(), destination: root.appendingPathComponent(modelID))
      let context = try await VLMModelFactory.shared.load(
        from: directory, using: #huggingFaceTokenizerLoader())
      let page = try page(64).asCIImage()
      let input = try await context.processor.prepare(
        input: UserInput(prompt: "Read.", images: [.ciImage(page)]))
      expect(input.text.tokens.size) == 13
      let color = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
      let png = try XCTUnwrap(
        CIContext().pngRepresentation(
          of: page, format: .RGBA8, colorSpace: color, options: [:]))
      try OCRFixture.request(
        model: modelID,
        png: png,
        imageFirst: false,
        crops: false,
        to: root.appendingPathComponent("base-chat-request.json"))
      let cropPage = try self.page(128).asCIImage()
      let cropPNG = try XCTUnwrap(
        CIContext().pngRepresentation(
          of: cropPage, format: .RGBA8, colorSpace: color, options: [:]))
      try OCRFixture.request(
        model: modelID,
        png: cropPNG,
        imageFirst: false,
        crops: true,
        to: root.appendingPathComponent("crop-chat-request.json"))
    }
  }

}

// MARK: - DeepseekOCRTests

extension DeepseekOCRTests {
  private final class FullHistoryReferenceCache: KVCacheSimple {
    private let prefix: Int
    private let window: Int

    init(prefix: Int, window: Int) {
      self.prefix = prefix
      self.window = window
      super.init()
    }

    override func makeMask(
      n count: Int,
      windowSize _: Int?,
      returnArray _: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
      let rows = (offset..<(offset + count)).flatMap { query in
        (0..<(offset + count)).map { key in
          key <= query && (key < prefix || key > query - window)
        }
      }
      return .array(MLXArray(rows, [count, offset + count]))
    }
  }

  func testOCRDecoderRetainsImagePromptAndSlidesGeneratedTokens() throws {
    try Device.withDefaultDevice(.cpu) {
      let settings = try JSONDecoder().decode(
        DeepseekOCRProcessorConfiguration.self, from: Data(processor.utf8))
      let pageProcessor = DeepseekOCRProcessor(settings, tokenizer: Tokens())
      let input = try pageProcessor.prepare(
        input: UserInput(prompt: "Read.", images: [page()]))
      let network = try model()
      let prefix = input.text.tokens.size
      let window = 4
      let capacity = prefix + window
      let bounded = try network.kvHeads.map { _ in
        try RotatingKVCache.referenceSliding(generatedWindow: window)
      }
      let reference = network.kvHeads.map { _ in
        FullHistoryReferenceCache(prefix: prefix, window: window)
      }
      let parameters = PrefillParameters(stepSize: 4)
      expect(RotatingKVCache(maxSize: capacity, keep: prefix).referenceSlidingWindow) == nil
      expect(bounded.compactMap(\.referenceSlidingWindow)) == [window, window]
      expect(bounded.compactMap(\.maxSize)) == [window, window]
      expect(
        try network.prepare(
          LMInput(text: input.text), cache: bounded, state: nil, prefill: parameters)
      ).to(throwError())
      expect(bounded.map(\.preservedPrefixTokens)) == [0, 0]
      try RotatingKVCache.bindReferencePrompt(in: bounded, tokens: 1)
      let current = try network.prepare(
        input, cache: bounded, state: nil, prefill: parameters)
      expect(bounded.map(\.preservedPrefixTokens)) == [prefix, prefix]
      expect(bounded.compactMap(\.referenceSlidingWindow)) == [window, window]
      expect(bounded.compactMap(\.maxSize)) == [capacity, capacity]
      let dense = try network.prepare(
        input, cache: reference, state: nil, prefill: parameters)
      guard case .logits(let actual) = current, case .logits(let expected) = dense else {
        fail("Expected image prefill logits.")
        return
      }
      expect(allClose(actual.logits, expected.logits, rtol: 1e-4, atol: 1e-4).item(Bool.self))
        == true

      try checkGeneration(
        network, prefix: prefix, window: window, bounded: bounded, reference: reference)
      let requestCaches = try network.kvHeads.map { _ in
        try RotatingKVCache.referenceSliding(generatedWindow: window)
      }
      var iterator = try TokenIterator(
        input: input,
        model: network,
        cache: requestCaches,
        parameters: GenerateParameters(maxTokens: 2, temperature: 0, prefill: parameters))
      expect(requestCaches.map(\.preservedPrefixTokens)) == [prefix, prefix]
      expect(iterator.next()) != nil
    }
  }

  private func checkGeneration(
    _ network: DeepseekOCR,
    prefix: Int,
    window: Int,
    bounded: [RotatingKVCache],
    reference: [FullHistoryReferenceCache]
  ) throws {
    let capacity = prefix + window
    let generated = [11, 19, 31, 28, 6, 17, 5, 29, 9]
    for (index, token) in generated.enumerated() {
      let ids = MLXArray([token], [1, 1])
      let logits = network(ids, cache: bounded)
      let expected = network(ids, cache: reference)
      expect(allClose(logits, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self)) == true
      expect(bounded.map(\.offset)) == [prefix + index + 1, prefix + index + 1]
    }

    let end = prefix + generated.count
    for (cache, expected) in zip(bounded, reference) {
      expect(cache.evictedTokenCount) == generated.count - window
      let rows = try XCTUnwrap(cache.currentKeyValues())
      for (actual, allRows) in zip([rows.0, rows.1], expected.state) {
        let retained = concatenated(
          [
            allRows[.ellipsis, ..<prefix, 0...],
            allRows[.ellipsis, (end - window)..<end, 0...],
          ], axis: 2)
        expect(actual.dim(2)) == capacity
        expect(allClose(actual, retained, rtol: 1e-4, atol: 1e-4).item(Bool.self)) == true
      }
    }

  }
  func testFactoryRejectsUnlimitedOCRWindowInDeepSeekOCRMetadata() async throws {
    await LMDModelTypes.registerDeepseekOCR()
    for (field, replacement) in [
      (#""model_type":"deepseekocr""#, #""model_type":"deepseekocr","sliding_window":128"#),
      (#""language_config":{"#, #""language_config":{"sliding_window_size":128,"#),
    ] {
      let data = Data(configuration.replacingOccurrences(of: field, with: replacement).utf8)
      do {
        _ = try await VLMTypeRegistry.shared.createModel(
          configuration: data, modelType: "deepseekocr")
        XCTFail("The factory ignored the checkpoint's sliding window.")
      } catch ModelFactoryError.invalidConfiguration(let reason) {
        expect(reason) == "Use a full-attention DeepSeek-OCR checkpoint."
        continue
      }
    }
  }
}
