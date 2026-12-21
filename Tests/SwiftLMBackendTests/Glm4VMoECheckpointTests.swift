//
//  Glm4VMoECheckpointTests.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Nimble
import Tokenizers
import XCTest

@testable import LMDModels

final class Glm4VMoECheckpointTests: XCTestCase {
  private static let metadata = """
    {"model_type":"glm4v_moe","architectures":["Glm4vMoeForConditionalGeneration"],
     "image_token_id":48,"video_token_id":49,"image_start_token_id":50,"image_end_token_id":51,
     "video_start_token_id":52,"video_end_token_id":53,"tie_word_embeddings":false,
     "text_config":{"model_type":"glm4v_moe_text","hidden_size":8,"intermediate_size":12,
       "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
       "vocab_size":64,"rms_norm_eps":0.00001,"attention_bias":true,"use_qk_norm":false,
       "hidden_act":"silu","max_position_embeddings":128,"eos_token_id":[2,5],
       "rope_theta":10000,"partial_rotary_factor":0.5,
       "rope_scaling":{"rope_type":"default","mrope_section":[1,1,2]},
       "first_k_dense_replace":1,"moe_intermediate_size":4,"n_routed_experts":4,
       "n_shared_experts":1,"num_experts_per_tok":2,"n_group":1,"topk_group":1,
       "norm_topk_prob":true,"routed_scaling_factor":1.0},
     "vision_config":{"model_type":"glm4v_moe","hidden_size":8,"depth":1,"num_heads":2,
       "attention_bias":false,"hidden_act":"silu","rms_norm_eps":0.00001,"image_size":56,
       "intermediate_size":12,"out_hidden_size":8,"patch_size":14,
       "spatial_merge_size":2,"temporal_patch_size":2}}
    """

  private static let processorMetadata = """
    {"processor_class":"Glm4vProcessor","image_processor_type":"Glm4vImageProcessor",
     "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,
     "patch_size":14,"temporal_patch_size":2,"size":{"shortest_edge":1568,"longest_edge":12544}}
    """

  func testUnfusedImageAndTextCheckpointRoundTrip() async throws {
    let export = ProcessInfo.processInfo.environment["LMD_GLM45V_FIXTURE_DIR"]
    let directory: URL
    if let export {
      guard export.hasPrefix("/") else { throw CocoaError(.fileWriteInvalidFileName) }
      directory = URL(fileURLWithPath: export, isDirectory: true)
    } else {
      directory = FileManager.default.temporaryDirectory.appendingPathComponent(
        UUID().uuidString)
      addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    }
    guard !FileManager.default.fileExists(atPath: directory.path) else {
      throw CocoaError(.fileWriteFileExists)
    }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    try await Device.withDefaultDevice(.cpu) {
      await LMDModelTypes.registerGlm4V()
      try await Self.checkRoundTrip(directory)
      if export != nil { try Self.writeBrokerRequests(directory) }
    }
  }

  private static func checkRoundTrip(_ directory: URL) async throws {
    let decoder = JSONDecoder()
    let config = try decoder.decode(Glm4VMoEConfiguration.self, from: Data(metadata.utf8))
    let source = try withRandomState(MLXRandom.RandomState(seed: 45)) { try Glm4V(config) }
    let raw = checkpoint(source)
    expect(raw["model.language_model.layers.1.mlp.experts.3.up_proj.weight"]?.shape) == [4, 8]
    var missing = raw
    missing["model.language_model.layers.1.mlp.experts.3.up_proj.weight"] = nil
    expect(try source.prepareCheckpoint(.init(weights: missing))).to(throwError())
    try Data(metadata.utf8).write(to: directory.appending(component: "config.json"))
    try Data(processorMetadata.utf8).write(
      to: directory.appending(component: "preprocessor_config.json"))
    try save(arrays: raw, url: directory.appending(component: "model.safetensors"))
    try writeTokenizer(directory)
    let context = try await VLMModelFactory.shared.load(
      from: directory, using: #huggingFaceTokenizerLoader())
    let loaded = try XCTUnwrap(context.model as? Glm4V)
    expect(context.configuration.eosTokenIds) == [2, 5]
    let text = try await context.processor.prepare(input: UserInput(prompt: "Read"))
    expect(text.text.tokens.asArray(Int.self)) == [3, 4]
    let image = try await context.processor.prepare(
      input: UserInput(prompt: "Read", images: [.ciImage(page(.red))]))
    expect(image.text.tokens.asArray(Int.self)) == [3, 50, 48, 48, 48, 48, 51, 4]
    expect(image.image?.pixels.shape) == [16, 1_176]
    expect(loaded.splitPreparedInput(image, droppingFirst: 3) == nil) == true
    expect(loaded.splitPreparedInput(image, droppingFirst: 7) != nil) == true
    let blue = try await context.processor.prepare(
      input: UserInput(prompt: "Read", images: [.ciImage(page(.blue))]))
    expect(blue.text.tokens.asArray(Int.self)) == image.text.tokens.asArray(Int.self)
    let firstImage = try continuation(loaded, input: image, step: 3)
    let secondImage = try continuation(loaded, input: blue, step: 3)
    expect(allClose(firstImage, secondImage).item(Bool.self)) == false
    for input in [text, image] {
      let expected = try continuation(source, input: input, step: 128)
      let actual = try continuation(loaded, input: input, step: 3)
      expect(actual.shape) == [1, 1, 64]
      expect(all(isFinite(actual)).item(Bool.self)) == true
      expect(allClose(actual, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self)) == true
    }
  }

  private static func continuation(_ model: Glm4V, input: LMInput, step: Int) throws
    -> MLXArray
  {
    let cache = try model.newCache(parameters: nil)
    let result = try model.prepare(
      input, cache: cache, state: nil, prefill: .init(stepSize: step))
    guard case .logits(let output) = result else {
      throw VLMError.processing("Expected logits.")
    }
    expect(cache.map(\.offset)) == [input.text.tokens.size, input.text.tokens.size]
    let next = model(.init(tokens: MLXArray([6], [1, 1])), cache: cache, state: output.state)
    return next.logits
  }

  private static func checkpoint(_ model: Glm4V) -> [String: MLXArray] {
    var weights: [String: MLXArray] = [:]
    for (key, tensor) in model.parameters().flattened() {
      let name = key.replacingOccurrences(of: "vision_tower.", with: "model.visual.")
        .replacingOccurrences(of: "language_model.model.", with: "model.language_model.")
        .replacingOccurrences(of: "language_model.lm_head.", with: "lm_head.")
      if let experts = name.range(of: ".switch_mlp.") {
        for index in 0..<tensor.dim(0) {
          let unstacked =
            name[..<experts.lowerBound] + ".experts.\(index)."
            + name[experts.upperBound...]
          weights[String(unstacked)] = tensor[index]
        }
      } else if name.hasSuffix(".patch_embed.proj.weight") {
        weights[name] = tensor.transposed(0, 4, 1, 2, 3)
      } else if name.hasSuffix(".downsample.weight") {
        weights[name] = tensor.transposed(0, 3, 1, 2)
      } else {
        weights[name] = tensor
      }
    }
    return weights
  }

  private static func page(_ color: CIColor) -> CIImage {
    CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 56, height: 56))
  }

  private static func writeTokenizer(_ directory: URL) throws {
    let markers = [
      "<|endoftext|>": 2, "<|endofassistant|>": 5, "<|image|>": 48, "<|video|>": 49,
      "<|begin_of_image|>": 50, "<|end_of_image|>": 51, "<|begin_of_video|>": 52,
      "<|end_of_video|>": 53,
    ]
    var vocabulary = markers
    vocabulary["<unk>"] = 0
    vocabulary["a"] = 3
    vocabulary["b"] = 4
    let used = Set(vocabulary.values)
    for index in 0..<64 where !used.contains(index) {
      vocabulary["<unused\(index)>"] = index
    }
    try OCRFixture.tokenizer(special: markers, vocabulary: vocabulary, directory: directory)
    let template =
      "a{% for message in messages %}{% for part in message.content %}"
      + "{% if part.type == 'image' %}<|begin_of_image|><|image|><|end_of_image|>{% endif %}"
      + "{% endfor %}{% endfor %}b"
    let settings = [
      "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>",
      "eos_token": "<|endoftext|>", "chat_template": template,
    ]
    try JSONEncoder().encode(settings).write(
      to: directory.appending(component: "tokenizer_config.json"))
  }

  private static func writeBrokerRequests(_ directory: URL) throws {
    let renderer = CIContext(options: [.useSoftwareRenderer: true])
    let image = try XCTUnwrap(
      renderer.pngRepresentation(
        of: page(.red), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()))
    try image.write(
      to: directory.appending(component: "image.png"), options: .withoutOverwriting)
    let url = "data:image/png;base64," + image.base64EncodedString()
    let text = JSONValue.string("Read")
    let vision = JSONValue.array([
      .object(["type": .string("text"), "text": text]),
      .object(["type": .string("image_url"), "image_url": .object(["url": .string(url)])]),
    ])
    for (name, content) in [("text", text), ("image", vision)] {
      let request: [String: JSONValue] = [
        "model": .string(directory.path),
        "messages": .array([.object(["role": .string("user"), "content": content])]),
        "max_tokens": .int(4),
        "temperature": .int(0),
        "stream": .bool(false),
      ]
      try JSONEncoder().encode(request).write(
        to: directory.appending(component: "\(name)-request.json"),
        options: .withoutOverwriting)
    }
  }
}
