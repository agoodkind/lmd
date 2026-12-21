//
//  ColQwen25EmbeddingTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Darwin
import Foundation
import LMDModels
import MLX
import MLXLMCommon
import Nimble
import XCTest

@testable import SwiftLMEmbed

final class ColQwen25EmbeddingTests: XCTestCase {
  private static let config = """
    {"model_type":"colqwen2_5","embedding_dim":8,"vlm_config":{
      "model_type":"qwen2_5_vl","hidden_size":64,"num_hidden_layers":2,
      "intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,
      "vocab_size":512,"max_position_embeddings":128,"tie_word_embeddings":true,
      "sliding_window":128,"use_sliding_window":false,"max_window_layers":2,
      "image_token_id":500,"video_token_id":501,"vision_start_token_id":502,
      "vision_end_token_id":503,"vision_token_id":504,
      "rope_scaling":{"type":"mrope","mrope_section":[2,3,3]},
      "vision_config":{
        "depth":2,"hidden_size":32,"intermediate_size":64,"out_hidden_size":64,
        "num_heads":2,"patch_size":16,"spatial_patch_size":16,"spatial_merge_size":2,
        "temporal_patch_size":2,"window_size":64,"fullatt_block_indexes":[1],
        "tokens_per_second":2,"in_chans":3
      }
    }}
    """

  private static let processor = """
    {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
     "min_pixels":1024,"max_pixels":4096,"merge_size":2,"patch_size":16,
     "temporal_patch_size":2,"image_processor_type":"Qwen2VLImageProcessor"}
    """

  func testTextQueryAndImageProjections() async throws {
    let environment = ProcessInfo.processInfo.environment
    let path =
      environment["LMD_COLQWEN25_FIXTURE_DIR"]
      ?? environment["TEST_RUNNER_LMD_COLQWEN25_FIXTURE_DIR"]
    let root: URL
    if let path {
      guard path.hasPrefix("/") else {
        fail("Set LMD_COLQWEN25_FIXTURE_DIR to a new absolute path.")
        return
      }
      root = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
    } else {
      root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    }
    guard mkdir(root.path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: root.path])
    }
    if path == nil { addTeardownBlock { try FileManager.default.removeItem(at: root) } }
    let model = root.appending(component: "colqwen25-fixture", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: model, withIntermediateDirectories: false)
    let text = "red"
    try await Device.withDefaultDevice(.cpu) {
      try Self.writeCheckpoint(to: model)
      let retriever = try await ColQwen25Retriever.load(configuration: .init(directory: model))
      let output = try await retriever.embed([
        .text(text), .query(text), .image(.ciImage(Self.redImage())),
      ])
      expect(output.count) == 3
      guard output.count == 3 else { return }
      expect(output[0].tokenCount) > 0
      expect(output[1].tokenCount) == output[0].tokenCount + 10
      expect(output[2].tokenCount) > output[0].tokenCount
      for item in output {
        expect(item.vectors.allSatisfy { $0.count == 8 }) == true
      }
    }
    if path != nil { try Self.writeBrokerRequests(text: text, modelDirectory: model, in: root) }
  }

  private static func writeBrokerTokenizer(vocabularySize: Int, to directory: URL) throws {
    let special: [String: Int] = [
      "<|unk|>": 0, "<|bos|>": 1, "<|image_pad|>": 500, "<|video_pad|>": 501,
      "<|vision_start|>": 502, "<|vision_end|>": 503, "<|endoftext|>": 505,
    ]
    let specialIDs = Set(special.values)
    var vocabulary = special
    for id in 0..<vocabularySize where !specialIDs.contains(id) {
      let code = id - 2
      if (32...126).contains(code) || code == 10, let scalar = Unicode.Scalar(code) {
        vocabulary[String(scalar)] = id
      } else {
        vocabulary["<|fixture_\(id)|>"] = id
      }
    }
    let added = special.sorted { $0.value < $1.value }.map { token, id in
      JSONValue.object([
        "id": .int(id), "content": .string(token), "single_word": .bool(false),
        "lstrip": .bool(false), "rstrip": .bool(false), "normalized": .bool(false),
        "special": .bool(true),
      ])
    }
    try write(
      [
        "version": .string("1.0"), "truncation": .null, "padding": .null,
        "added_tokens": .array(added), "normalizer": .null, "pre_tokenizer": .null,
        "post_processor": .null, "decoder": .object(["type": .string("Fuse")]),
        "model": .object([
          "type": .string("BPE"), "unk_token": .string("<|unk|>"),
          "vocab": .object(vocabulary.mapValues(JSONValue.int)), "merges": .array([]),
          "fuse_unk": .bool(false), "byte_fallback": .bool(false),
        ]),
      ],
      as: "tokenizer.json",
      in: directory)
    try write(
      [
        "tokenizer_class": .string("PreTrainedTokenizerFast"), "bos_token": .string("<|bos|>"),
        "eos_token": .string("<|endoftext|>"), "unk_token": .string("<|unk|>"),
      ],
      as: "tokenizer_config.json",
      in: directory)
  }

  private static func writeBrokerRequests(text: String, modelDirectory: URL, in directory: URL)
    throws
  {
    let context = CIContext(options: [.useSoftwareRenderer: true])
    let png = try XCTUnwrap(
      context.pngRepresentation(
        of: redImage(), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()))
    try png.write(to: directory.appending(component: "image.png"), options: .withoutOverwriting)
    let image = JSONValue.object([
      "image": .string("data:image/png;base64,\(png.base64EncodedString())")
    ])
    let model = JSONValue.string(modelDirectory.path)
    try write(
      ["model": model, "input": .string(text)], as: "text-embedding-request.json", in: directory)
    try write(
      ["model": model, "items": .array([image])], as: "image-embedding-request.json", in: directory)
    try write(
      [
        "model": model, "items": .array([.object(["text": .string(text)]), image]),
        "encoding_format": .string("base64"),
      ],
      as: "mixed-embedding-request.json",
      in: directory)
    try write(
      [
        "model": model, "query": .string(text),
        "documents": .array([.string(text), .string("blue")]),
        "top_n": .int(2), "return_documents": .bool(true),
      ],
      as: "text-rerank-request.json",
      in: directory)
  }

  private static func write(_ value: [String: JSONValue], as name: String, in directory: URL) throws
  {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(value).write(
      to: directory.appending(component: name), options: .withoutOverwriting)
  }

  private static func redImage() -> CIImage {
    CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))
  }

  private static func writeCheckpoint(to directory: URL) throws {
    let data = Data(config.utf8)
    let media = Data(processor.utf8)
    try data.write(to: directory.appending(component: "config.json"))
    try media.write(to: directory.appending(component: "preprocessor_config.json"))
    let geometry = try ColQwen25Geometry(configuration: data, preprocessor: media)
    try writeBrokerTokenizer(
      vocabularySize: geometry.backbone.textConfiguration.vocabularySize, to: directory)
    let model = withRandomState(MLXRandom.RandomState(seed: 25)) { ColQwen25Model(geometry) }
    let weights = Dictionary(
      uniqueKeysWithValues: model.parameters().flattened().map { name, value in
        let key = name.replacingOccurrences(
          of: "vlm.language_model.model.", with: "vlm.model.language_model."
        )
        .replacingOccurrences(of: "vlm.vision_tower.", with: "vlm.model.visual.")
        return (key, value)
      })
    try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
  }
}
