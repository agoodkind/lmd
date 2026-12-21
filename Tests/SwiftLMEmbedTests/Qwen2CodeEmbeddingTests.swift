//
//  Qwen2CodeEmbeddingTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Foundation
import MLX
import MLXEmbedders
import Nimble
import SwiftLMCore
import SwiftLMTrace
import XCTest

@testable import SwiftLMEmbed

final class Qwen2CodeEmbeddingTests: XCTestCase {
  private static let metadata = """
    {"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"vocab_size":32,
     "hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
     "rms_norm_eps":0.000001,"intermediate_size":32,"max_position_embeddings":64,
     "matryoshka_dims":[16,4],"prompt_names":["query","passage"],"task_names":["nl2code"]}
    """

  func testQwen2CodeEmbeddingPoolsLastRealTokenAndPreservesDirection() async throws {
    try await Device.withDefaultDevice(.cpu) {
      await Qwen2CodeEmbedding.register()
      let model = try await EmbedderTypeRegistry.shared.createModel(
        configuration: Data(Self.metadata.utf8), modelType: "qwen2")
      let ids = [[1, 4], [1, 7, 9, 6]]
      let result = try MLXEmbeddingBackend.embeddings(
        ids,
        model: model,
        pooling: Pooling(strategy: .first),
        padding: 4,
        trace: TraceContext(modelID: "qwen2", modelKind: .embedding))
      expect(result.realTokens) == 6
      guard case .vectors(let rows) = result.output else {
        fail("Qwen2 code embeddings should pool one vector per input.")
        return
      }
      expect(rows.count) == ids.count
      for (tokens, row) in zip(ids, rows) {
        let output = model(
          MLXArray(tokens).reshaped(1, tokens.count),
          positionIds: nil,
          tokenTypeIds: nil,
          attentionMask: nil)
        let hidden = try XCTUnwrap(output.hiddenStates)
        let expected = hidden[0, tokens.count - 1].asType(.float32).l2Normalized()
        expect(allClose(MLXArray(row), expected, atol: 1e-5).item(Bool.self)) == true
      }
    }
  }

  func testExportCodeEmbeddingBrokerFixture() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment["LMD_QWEN2_CODE_FIXTURE_DIR"]
        ?? environment["TEST_RUNNER_LMD_QWEN2_CODE_FIXTURE_DIR"]
    else { throw XCTSkip("Set LMD_QWEN2_CODE_FIXTURE_DIR to export the checkpoint and request.") }
    guard path.hasPrefix("/") else {
      fail("Set LMD_QWEN2_CODE_FIXTURE_DIR to a new absolute path.")
      return
    }
    let root = URL(fileURLWithPath: path, isDirectory: true).standardizedFileURL
    guard mkdir(root.path, 0o700) == 0 else {
      throw NSError(
        domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSFilePathErrorKey: root.path])
    }
    try await Device.withDefaultDevice(.cpu) {
      try await Self.exportCheckpoint(in: root)
    }
  }

  private static func exportCheckpoint(in root: URL) async throws {
    let directory = root.appending(component: "qwen2-code-embedding", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let inputs = ["x=1", "return x", "x=1"]
    let tokens = [[1, 3, 4, 5, 2], [1, 6, 7, 8, 9, 6, 10, 11, 3, 2], [1, 3, 4, 5, 2]]
    let contents = Data(metadata.utf8)
    await Qwen2CodeEmbedding.register()
    let model = try await withRandomState(MLXRandom.RandomState(seed: 42)) {
      try await EmbedderTypeRegistry.shared.createModel(configuration: contents, modelType: "qwen2")
    }
    let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try MLX.save(arrays: weights, url: directory.appending(component: "model.safetensors"))
    try contents.write(
      to: directory.appending(component: "config.json"), options: .withoutOverwriting)
    try Data(tokenizer.utf8).write(
      to: directory.appending(component: "tokenizer.json"), options: .withoutOverwriting)
    try Data(tokenizerConfig.utf8).write(
      to: directory.appending(component: "tokenizer_config.json"), options: .withoutOverwriting)

    let serial = try tokens.map { ids in try serialLast(ids, model: model) }
    let descriptor = ModelDescriptor(
      id: directory.path,
      displayName: directory.lastPathComponent,
      path: directory.path,
      kind: .embedding)
    let backend = try EmbeddingBackendFactory.makeBackend(descriptor: descriptor)
    let previousCacheLimit = Memory.cacheLimit
    defer {
      backend.shutdown()
      Memory.cacheLimit = previousCacheLimit
    }
    try await backend.launch()
    let batch = try await backend.embed(inputs: inputs)
    let count = tokens.reduce(0) { $0 + $1.count }
    guard case .vectors(let rows) = batch.output,
      batch.realTokens == count, rows.map(\.count) == [16, 16, 16]
    else {
      fail("Expected three 16-element embeddings and usage for the unpadded inputs.")
      return
    }
    let followsReference = zip(rows, serial).allSatisfy { actual, expected in
      allClose(MLXArray(actual), MLXArray(expected), atol: 1e-5).item(Bool.self)
    }
    guard followsReference else {
      fail("The code embedding batch did not match the serial last-token reference.")
      return
    }
    try write(
      BatchRequest(model: descriptor.id, input: inputs),
      name: "batch-embedding-request.json",
      in: root)
    let serialRows = serial.enumerated().map { Row(index: $0.offset, embedding: $0.element) }
    let response = BatchResponse(
      model: descriptor.id, data: serialRows, usage: Usage(promptTokens: count, totalTokens: count))
    try write(response, name: "batch-embedding-expected.json", in: root)
  }

  private static func serialLast(_ tokens: [Int], model: any EmbeddingModel) throws -> [Float] {
    let output = model(
      MLXArray(tokens).reshaped(1, tokens.count),
      positionIds: nil,
      tokenTypeIds: nil,
      attentionMask: nil)
    let hidden = try XCTUnwrap(output.hiddenStates)
    return hidden[0, tokens.count - 1].asType(.float32).l2Normalized().asArray(Float.self)
  }

  private static func write(_ value: some Encodable, name: String, in root: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(value).write(
      to: root.appending(component: name), options: .withoutOverwriting)
  }

  private struct BatchRequest: Encodable {
    let model: String
    let input: [String]
  }

  private struct BatchResponse: Encodable {
    let object = "list"
    let model: String
    let data: [Row]
    let usage: Usage
  }

  private struct Row: Encodable {
    let object = "embedding"
    let index: Int
    let embedding: [Float]
  }

  private struct Usage: Encodable {
    let promptTokens: Int
    let totalTokens: Int

    enum CodingKeys: String, CodingKey {
      case promptTokens = "prompt_tokens"
      case totalTokens = "total_tokens"
    }
  }

  private static let tokenizer = """
    {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
     "normalizer":null,"pre_tokenizer":null,"decoder":{"type":"Fuse"},
     "post_processor":{"type":"TemplateProcessing",
       "single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},
                 {"SpecialToken":{"id":"</s>","type_id":0}}],
       "pair":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},
               {"Sequence":{"id":"B","type_id":1}},{"SpecialToken":{"id":"</s>","type_id":0}}],
       "special_tokens":{"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]},
                         "</s>":{"id":"</s>","ids":[2],"tokens":["</s>"]}}},
     "model":{"type":"BPE","unk_token":"<unk>","fuse_unk":false,"byte_fallback":false,
      "merges":[],"vocab":{"<unk>":0,"<s>":1,"</s>":2,"x":3,"=":4,"1":5,
                           "r":6,"e":7,"t":8,"u":9,"n":10," ":11}}}
    """

  private static let tokenizerConfig = """
    {"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<s>","eos_token":"</s>",
     "unk_token":"<unk>","model_max_length":64}
    """
}
