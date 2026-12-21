//
//  Siglip2ImageEmbeddingTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// Copyright © 2026 MLX Swift LM Contributors.

import CoreImage
import Darwin
import Foundation
import LMDModels
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Nimble
import Tokenizers
import XCTest

@testable import SwiftLMEmbed

final class Siglip2ImageEmbeddingTests: XCTestCase {
  private let textConfiguration = """
    {"model_type":"siglip2_text_model","vocab_size":8,"hidden_size":8,
     "intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,
     "max_position_embeddings":4}
    """

  private struct UnusedTokenizer: TokenizerLoader {
    func load(from _: URL) throws -> any MLXLMCommon.Tokenizer {
      throw Siglip2ImageEmbedding.Error.unsupportedInput
    }
  }

  private let fixedConfiguration = """
    {"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model","hidden_size":8,
     "intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,
     "patch_size":2,"image_size":4},"text_config":{"model_type":"siglip_text_model","vocab_size":8}}
    """

  private let fixedProcessor = """
    {"image_processor_type":"SiglipImageProcessor","processor_class":"SiglipProcessor",
     "size":{"height":4,"width":4},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
     "resample":2,"rescale_factor":0.00392156862745098,"do_convert_rgb":null,
     "do_resize":true,"do_rescale":true,"do_normalize":true}
    """

  private func fixtureRoot(_ key: String) throws -> URL {
    let environment = ProcessInfo.processInfo.environment
    let path = environment[key] ?? environment["TEST_RUNNER_" + key]
    let root: URL
    if let path {
      guard path.hasPrefix("/") else {
        throw CocoaError(.fileWriteInvalidFileName)
      }
      root = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
    } else {
      root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }
    guard mkdir(root.path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain,
        code: Int(errno),
        userInfo: [NSFilePathErrorKey: root.path])
    }
    if path == nil {
      addTeardownBlock { try FileManager.default.removeItem(at: root) }
    }
    return root
  }

  func testExportBrokerFixture() async throws {
    let root = try fixtureRoot("LMD_SIGLIP2_FIXTURE_DIR")
    await Siglip2ImageEmbedding.register()
    let destination = root.appendingPathComponent("siglip2-naflex-fixture", isDirectory: true)
    let directory = try checkpoint(textConfig: textConfiguration, destination: destination)
    try writeBrokerTokenizer(to: directory)

    let image = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 4, height: 4))
    let renderer = CIContext(options: [.useSoftwareRenderer: true])
    let png = try XCTUnwrap(
      renderer.pngRepresentation(
        of: image, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()))
    let imageFile = root.appendingPathComponent("image.png")
    try png.write(to: imageFile)
    try await Device.withDefaultDevice(.cpu) {
      _ = try writeCombinedWeights(to: directory)
      expect(Siglip2ImageEmbedding.supportsCheckpoint(at: directory)) == true
      let model = try await MultimodalEmbeddingFactory.load(
        modelDirectory: directory, tokenizerLoader: #huggingFaceTokenizerLoader())
      let modalities = await model.supportedModalities
      expect(modalities) == [.image, .text]
      let counted = try XCTUnwrap(model as? any CountedMultimodalEmbedding)
      let batch = try await counted.embedWithUsage([
        EmbeddingInput(text: "A"), EmbeddingInput([.image(.url(imageFile))]),
      ])
      expect(batch.tokenCounts) == [2, 4]
      expect(batch.vectors.count) == 2
      let normalized = batch.vectors.allSatisfy { row in
        row.count == 8 && row.allSatisfy(\.isFinite)
          && abs(row.reduce(Float(0)) { $0 + $1 * $1 } - 1) < 1e-5
      }
      expect(normalized) == true
    }

    let imageItem = JSONValue.object([
      "image": .string("data:image/png;base64," + png.base64EncodedString())
    ])
    let model = JSONValue.string(directory.path)
    let requests: [(String, JSONValue)] = [
      ("image-embedding-request.json", .object(["model": model, "items": .array([imageItem])])),
      ("text-embedding-request.json", .object(["model": model, "input": .string("A")])),
      (
        "batch-embedding-request.json",
        .object([
          "model": model, "items": .array([.object(["text": .string("A")]), imageItem]),
          "encoding_format": .string("base64"),
        ])
      ),
    ]
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    for (name, body) in requests {
      try encoder.encode(body).write(
        to: root.appendingPathComponent(name), options: .withoutOverwriting)
    }
  }

  func testExportFixedBrokerFixture() async throws {
    let root = try fixtureRoot("LMD_FIXED_SIGLIP_FIXTURE_DIR")
    await Siglip2ImageEmbedding.register()
    try await Device.withDefaultDevice(.cpu) {
      try await exportFixedFixture(to: root)
    }
  }
}

// MARK: - Siglip2ImageEmbeddingTests

extension Siglip2ImageEmbeddingTests {
  private func checkpoint(textConfig: String, destination directory: URL) throws -> URL {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let textField = ", \"text_config\": \(textConfig)"
    let config = """
      {"model_type":"siglip2","architectures":["Siglip2Model"],
       "vision_config":{"model_type":"siglip2_vision_model","hidden_size":8,
       "intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,
       "patch_size":2,"num_patches":4}\(textField)}
      """
    let processor = """
      {"image_processor_type":"Siglip2ImageProcessorFast","patch_size":2,"max_num_patches":4,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"resample":2,
       "rescale_factor":0.00392156862745098,"do_resize":true,"do_rescale":true,"do_normalize":true}
      """
    try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: directory.appendingPathComponent("preprocessor_config.json"))
    try Data(#"{"pad_token":"<pad>"}"#.utf8)
      .write(to: directory.appendingPathComponent("tokenizer_config.json"))
    return directory
  }

  private func visionWeights(_ fixture: Siglip2ImageModel) throws -> [String: MLXArray] {
    var weights = Dictionary(uniqueKeysWithValues: fixture.parameters().flattened())
    for key in weights.keys.filter({ $0.hasPrefix("head.") }) {
      weights["vision_model." + key] = weights.removeValue(forKey: key)
    }
    let prefix = "vision_model.head.attention."
    for suffix in ["weight", "bias"] {
      let qkv = try ["q_proj", "k_proj", "v_proj"].map { projection in
        let weight = weights.removeValue(forKey: prefix + projection + "." + suffix)
        return try XCTUnwrap(weight)
      }
      weights[prefix + "in_proj_" + suffix] = concatenated(qkv)
    }
    return weights
  }

  private func visionModel() -> Siglip2ImageModel {
    withRandomState(MLXRandom.RandomState(seed: 87)) {
      Siglip2ImageModel(
        .init(
          hiddenSize: 8,
          intermediateSize: 16,
          numHiddenLayers: 1,
          numAttentionHeads: 2,
          numChannels: 3,
          numPatches: 4,
          patchSize: 2,
          layerNormEps: 1e-6))
    }
  }

  private func writeCombinedWeights(to directory: URL) throws -> Siglip2TextModel {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let settings = try decoder.decode(
      Siglip2TextModel.Configuration.self, from: Data(textConfiguration.utf8))
    let text = withRandomState(MLXRandom.RandomState(seed: 88)) {
      Siglip2TextModel(settings)
    }
    var weights = try visionWeights(visionModel())
    for (key, tensor) in text.parameters().flattened() {
      weights["text_model." + key] = tensor
    }
    try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
    return text
  }

  private func writeBrokerTokenizer(to directory: URL) throws {
    let tokenizer = """
      {"version":"1.0","truncation":null,"padding":null,"added_tokens":[
        {"id":0,"content":"<pad>","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":true},
        {"id":1,"content":"<eos>","single_word":false,"lstrip":false,
         "rstrip":false,"normalized":false,"special":true}],
       "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},
       "model":{"type":"BPE","unk_token":"<unk>",
       "vocab":{"<pad>":0,"<eos>":1,"<unk>":2,"B":3,"C":4,"D":5,"E":6,"A":7},
       "merges":[],"fuse_unk":false,"byte_fallback":false}}
      """
    try Data(tokenizer.utf8).write(to: directory.appendingPathComponent("tokenizer.json"))
    let settings = """
      {"tokenizer_class":"PreTrainedTokenizerFast","pad_token":"<pad>","eos_token":"<eos>",
       "unk_token":"<unk>","model_max_length":4}
      """
    try Data(settings.utf8).write(to: directory.appendingPathComponent("tokenizer_config.json"))
  }

}

// MARK: - Siglip2ImageEmbeddingTests

extension Siglip2ImageEmbeddingTests {
  private func writeFixedCheckpoint(to directory: URL, weights source: [String: MLXArray]) throws {
    try Data(fixedConfiguration.utf8).write(
      to: directory.appendingPathComponent("config.json"), options: .withoutOverwriting)
    try Data(fixedProcessor.utf8).write(
      to: directory.appendingPathComponent("preprocessor_config.json"), options: .withoutOverwriting
    )
    var weights = source
    let patch = "vision_model.embeddings.patch_embedding.weight"
    let linear = try XCTUnwrap(weights[patch])
    weights[patch] = linear.reshaped(8, 2, 2, 3).transposed(0, 3, 1, 2)
    try MLX.save(arrays: weights, url: directory.appendingPathComponent("model.safetensors"))
  }

  private func fixedSerialReference(_ rgb: [UInt8], fixture: Siglip2ImageModel) -> MLXArray {
    let normalized = rgb.map { (Float($0) / 255 - 0.5) / 0.5 }
    let samples = Array(repeating: normalized, count: 4 * 2 * 2).flatMap(\.self)
    let patches = MLXArray(samples, [1, 4, 12])
    let reference = fixture.head(fixture.vision(patches, spatialShapes: [(2, 2)], mask: nil))
    return reference / MLXLinalg.norm(reference)
  }

  private func exportFixedFixture(to root: URL) async throws {
    let id = "fixture/siglip-fixed"
    let directory = root.appendingPathComponent("models").appendingPathComponent(id)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let fixture = visionModel()
    try writeFixedCheckpoint(to: directory, weights: visionWeights(fixture))
    let model = try await MultimodalEmbeddingFactory.load(
      modelDirectory: directory, tokenizerLoader: UnusedTokenizer())
    let modalities = await model.supportedModalities
    expect(modalities) == [.image]
    let counted = try XCTUnwrap(model as? any CountedMultimodalEmbedding)
    let colors: [[UInt8]] = [[255, 64, 0], [0, 128, 255]]
    let landscape = try writeFixedPNG(
      rgb: colors[0],
      width: 8,
      height: 4,
      to: root.appendingPathComponent("landscape.png"))
    let portrait = try writeFixedPNG(
      rgb: colors[1],
      width: 4,
      height: 8,
      to: root.appendingPathComponent("portrait.png"))
    let requests = [landscape, portrait]
    let inputs = requests.map { EmbeddingInput([.image(.url($0.url))]) }
    // Build fresh inputs for the second request because embedding consumes the array.
    let single = try await counted.embedWithUsage([EmbeddingInput([.image(.url(landscape.url))])])
    let batch = try await counted.embedWithUsage(inputs)
    expect(single.tokenCounts) == [4]
    expect(batch.tokenCounts) == [4, 4]
    expect(single.vectors.map(\.count)) == [8]
    expect(batch.vectors.map(\.count)) == [8, 8]
    let references = colors.map { fixedSerialReference($0, fixture: fixture) }
    expect(allClose(MLXArray(single.vectors[0]), references[0]).item(Bool.self)) == true
    for (actual, reference) in zip(batch.vectors, references) {
      expect(allClose(MLXArray(actual), reference).item(Bool.self)) == true
    }
    expect(allClose(references[0], references[1]).item(Bool.self)) == false
    do {
      _ = try await counted.embedWithUsage([EmbeddingInput(text: "unsupported")])
      fail("The image model accepted text.")
    } catch let error as Siglip2ImageEmbedding.Error {
      guard error == .unsupportedInput else { throw error }
    }
    let rows = references.map { $0.asArray(Float.self) }
    let imageItems = requests.map { image -> JSONValue in
      .object(["image": .string("data:image/png;base64," + image.png.base64EncodedString())])
    }
    try writeFixedRequests(model: id, items: imageItems, vectors: rows, to: root)
  }

  private func writeFixedPNG(rgb: [UInt8], width: Int, height: Int, to url: URL) throws
    -> (png: Data, url: URL)
  {
    let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
    let rgba = Data(Array(repeating: rgb + [255], count: width * height).flatMap(\.self))
    let image = CIImage(
      bitmapData: rgba,
      bytesPerRow: width * 4,
      size: CGSize(width: width, height: height),
      format: .RGBA8,
      colorSpace: space)
    let renderer = CIContext(options: [.useSoftwareRenderer: true])
    let png = try XCTUnwrap(
      renderer.pngRepresentation(of: image, format: .RGBA8, colorSpace: space))
    try png.write(to: url, options: .withoutOverwriting)
    return (png, url)
  }

  private struct FixedBrokerReference: Encodable {
    let singleVectors: [[Float]]
    let batchVectors: [[Float]]
    let singlePromptTokens = 4
    let batchPromptTokens = 8
    let dimensions = 8
    let textStatus = 400
    let textErrorType = "invalid_request_error"
  }

  private func writeFixedRequests(
    model: String, items: [JSONValue], vectors: [[Float]], to root: URL
  )
    throws
  {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let bodies: [(String, JSONValue)] = [
      (
        "image-embedding-request.json",
        .object([
          "model": .string(model), "items": .array(Array(items.prefix(1))),
        ])
      ),
      (
        "batch-embedding-request.json",
        .object([
          "model": .string(model), "items": .array(items),
        ])
      ),
      (
        "text-rejected-request.json",
        .object([
          "model": .string(model), "input": .string("unsupported"),
        ])
      ),
    ]
    for (name, body) in bodies {
      try encoder.encode(body).write(
        to: root.appendingPathComponent(name), options: .withoutOverwriting)
    }
    let expected = FixedBrokerReference(
      singleVectors: Array(vectors.prefix(1)), batchVectors: vectors)
    try encoder.encode(expected).write(
      to: root.appendingPathComponent("embedding-expected.json"), options: .withoutOverwriting)
  }

}
