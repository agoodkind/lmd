//
//  ModelCatalogKindTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-19.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMCore
@testable import SwiftLMRuntime

final class ModelCatalogKindTests: XCTestCase {
  private func tempModelDir() throws -> String {
    let base = FileManager.default.temporaryDirectory
    let dir = base.appendingPathComponent("lmd-kind-test-\(UUID().uuidString)", isDirectory: true)
      .path
    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    return dir
  }

  private func writeConfig<T: Encodable>(_ dir: String, value: T) throws {
    try writeJSON(value, to: "\(dir)/config.json")
  }

  private func writeJSON<T: Encodable>(_ value: T, to path: String) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(value)
    try data.write(to: URL(fileURLWithPath: path), options: [.atomic])
  }

  func testSentenceBertConfigImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeJSON(EmptyJSONFixture(), to: "\(dir)/sentence_bert_config.json")
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "llama"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "m", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testModulesJsonImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeJSON(EmptyJSONFixture(), to: "\(dir)/modules.json")
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "llama"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "m", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testArchitectureBertImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeConfig(
      dir,
      value: CatalogConfigFixture(
        architectures: ["BertModel"],
        modelType: "bert"
      )
    )
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "m", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testSnowflakeArcticArchitectureImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeConfig(
      dir,
      value: CatalogConfigFixture(architectures: ["SnowflakeArcticEmbeddingModel"])
    )
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "m", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testNVIDIAMistralBidirectionalArchitectureImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeConfig(
      dir,
      value: CatalogConfigFixture(
        architectures: ["MistralBiDirectionalModel"],
        modelType: "mistralbidirectional"
      )
    )
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir,
      displayName: "NV-EmbedCode-7b-v1",
      slug: "nvidia/NV-EmbedCode-7b-v1",
      fileManager: .default
    )
    expect(kind) == .embedding
  }

  func testModelTypeBertImpliesEmbedding() throws {
    let dir = try tempModelDir()
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "bert"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "m", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testModernBertEmbeddingsDoNotRequireSentenceTransformerMetadata() throws {
    let dir = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: dir) }
    for config in [
      CatalogConfigFixture(architectures: ["ModernBertModel"]),
      CatalogConfigFixture(architectures: ["ModernBertForMaskedLM"]),
      CatalogConfigFixture(modelType: "modernbert"),
    ] {
      try writeConfig(dir, value: config)
      let kind = ModelCatalog.inferModelKind(
        modelDir: dir, displayName: "encoder", slug: nil, fileManager: .default)
      expect(kind) == .embedding
    }
  }

  func testSequenceClassificationUsesTheRerankRouteBeforeEmbeddingHints() throws {
    let dir = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: dir) }
    try writeJSON(EmptyJSONFixture(), to: "\(dir)/modules.json")
    for (modelType, architecture) in [
      ("modernbert", "ModernBertForSequenceClassification"),
      ("xlm-roberta", "XLMRobertaForSequenceClassification"),
    ] {
      try writeConfig(
        dir, value: CatalogConfigFixture(architectures: [architecture], modelType: modelType))
      let kind = ModelCatalog.inferModelKind(
        modelDir: dir, displayName: "bge-reranker", slug: nil, fileManager: .default)
      expect(kind) == .chat
    }
  }

  func testEmbeddingGemma2CatalogRecognizesBothTextAndMultimodalCheckpoints() throws {
    let dir = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: dir) }
    for family in ["embedding_gemma2", "embedding_gemma2_text"] {
      try writeConfig(dir, value: CatalogConfigFixture(modelType: family))
      let kind = ModelCatalog.inferModelKind(
        modelDir: dir, displayName: "encoder", slug: nil, fileManager: .default)
      expect(kind) == .embedding
    }
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "gemma4"))
    let chat = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "gemma4", slug: nil, fileManager: .default)
    expect(chat) == .chat
  }

  func testEmbeddingCatalogReportsOnlyMediaThatTheRouteAccepts() throws {
    let root = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: root) }
    let directory = URL(fileURLWithPath: root).appendingPathComponent("fixture-embedding")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    try Data().write(to: directory.appendingPathComponent("model.safetensors"))
    let catalog = ModelCatalog(roots: [root])
    let config = directory.appendingPathComponent("config.json")
    let gemma = """
      {"model_type":"embedding_gemma2","vision_config":{},"image_token_id":7,
       "boi_token_id":5,"eoi_token_id":6,"video_token_id":8,"audio_config":{},
       "audio_token_id":9,"boa_token_id":10,"eoa_token_index":11}
      """
    try Data(gemma.utf8).write(to: config)
    expect(catalog.allModels().first?.capabilities) == .textOnly
    try Data(#"{"feature_extractor":{}}"#.utf8)
      .write(to: directory.appendingPathComponent("processor_config.json"))
    let entry = try XCTUnwrap(catalog.allModels().first)
    expect(entry.kind) == .embedding
    expect(entry.capabilities) == ModelCapabilities(vision: true, audio: true)
    let qwen = """
      {"model_type":"qwen3_vl","architectures":["Qwen3VLForConditionalGeneration"],
       "vision_config":{},"image_token_id":500,"video_token_id":501}
      """
    try Data(qwen.utf8).write(to: config)
    expect(catalog.allModels().first?.capabilities) == .textOnly
    try Data(#"{"patch_size":16}"#.utf8)
      .write(to: directory.appendingPathComponent("preprocessor_config.json"))
    let image = try XCTUnwrap(catalog.allModels().first)
    expect(image.kind) == .embedding
    expect(image.capabilities) == ModelCapabilities(vision: true)
  }

  func testFixedSiglipAdvertisesImagesWithACompatibleResizeGrid() throws {
    let path = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: path) }
    let directory = URL(fileURLWithPath: path)
    let model = #"{"model_type":"siglip","vision_config":{"model_type":"siglip_vision_model"}}"#
    try Data(model.utf8).write(to: directory.appendingPathComponent("config.json"))
    let processor = """
      {"image_processor_type":"SiglipImageProcessor","processor_class":"SiglipProcessor",
       "size":{"height":224,"width":224},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
       "resample":2,"rescale_factor":0.00392156862745098,
       "do_resize":true,"do_rescale":true,"do_normalize":true}
      """
    let file = directory.appendingPathComponent("preprocessor_config.json")
    try Data(processor.utf8).write(to: file)
    let kind = ModelCatalog.inferModelKind(
      modelDir: path, displayName: "fixture", slug: nil, fileManager: .default)
    expect(kind) == .embedding
    expect(ModelCatalog.inferModelCapabilities(modelDir: path, kind: kind, fileManager: .default))
      == ModelCapabilities(text: false, vision: true)
    let wrong = processor.replacingOccurrences(of: #""width":224"#, with: #""width":192"#)
    try Data(wrong.utf8).write(to: file)
    expect(ModelCatalog.inferModelCapabilities(modelDir: path, kind: kind, fileManager: .default))
      == ModelCapabilities(text: false)
  }

  func testSiglip2NaFlexAdvertisesAvailableEmbeddingTowers() throws {
    let path = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: path) }
    let directory = URL(fileURLWithPath: path)
    let model = """
      {"model_type":"siglip2","architectures":["Siglip2Model"],
       "vision_config":{"model_type":"siglip2_vision_model"}}
      """
    try Data(model.utf8).write(to: directory.appendingPathComponent("config.json"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: path, displayName: "fixture", slug: nil, fileManager: .default)
    expect(kind) == .embedding
    let processor = """
      {"image_processor_type":"Siglip2ImageProcessorFast","patch_size":16,"max_num_patches":256,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"resample":2,
       "rescale_factor":0.00392156862745098,"do_resize":true,"do_rescale":true,"do_normalize":true}
      """
    let file = directory.appendingPathComponent("preprocessor_config.json")
    try Data(processor.utf8).write(to: file)
    expect(ModelCatalog.inferModelCapabilities(modelDir: path, kind: kind, fileManager: .default))
      == ModelCapabilities(text: false, vision: true)
    try Data(processor.replacingOccurrences(of: "\"patch_size\":16", with: "\"patch_size\":8").utf8)
      .write(to: file)
    expect(ModelCatalog.inferModelCapabilities(modelDir: path, kind: kind, fileManager: .default))
      == ModelCapabilities(text: false)
    let textConfig = #"{"model_type":"siglip2_text_model","vocab_size":256000}"#
    let dual = model.replacingOccurrences(
      of: "\"vision_config\"", with: "\"text_config\":\(textConfig),\"vision_config\"")
    try Data(dual.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: file)
    for name in ["tokenizer.json", "tokenizer_config.json"] {
      try Data("{}".utf8).write(to: directory.appendingPathComponent(name))
    }
    expect(ModelCatalog.inferModelCapabilities(modelDir: path, kind: kind, fileManager: .default))
      == ModelCapabilities(text: true, vision: true)
  }

  func testCapabilitiesDecodeOlderBrokerResponsesWithoutAudio() throws {
    let old = Data(#"{"text":true,"vision":true,"video":false}"#.utf8)
    let decoded = try JSONDecoder().decode(ModelCapabilities.self, from: old)
    expect(decoded) == ModelCapabilities(vision: true)
  }

  func testLFM2ArchitectureTakesPrecedenceOverEmbeddingNameHints() throws {
    let dir = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: dir) }
    try writeConfig(
      dir, value: CatalogConfigFixture(architectures: ["Lfm2BidirectionalModel"], modelType: "lfm2")
    )
    let encoder = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "encoder", slug: nil, fileManager: .default)
    expect(encoder) == .embedding
    try writeConfig(
      dir, value: CatalogConfigFixture(architectures: ["Lfm2ForCausalLM"], modelType: "lfm2"))
    let causal = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "embedding", slug: nil, fileManager: .default)
    expect(causal) == .chat
  }

  func testLlamaStaysChat() throws {
    let dir = try tempModelDir()
    try writeConfig(
      dir,
      value: CatalogConfigFixture(
        architectures: ["LlamaForCausalLM"],
        modelType: "llama"
      )
    )
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "qwen", slug: nil, fileManager: .default)
    expect(kind) == .chat
  }

  func testQwen2CodeEmbeddingUsesCheckpointMetadata() throws {
    let dir = try tempModelDir()
    addTeardownBlock { try FileManager.default.removeItem(atPath: dir) }
    let config = URL(fileURLWithPath: dir).appendingPathComponent("config.json")
    let encoder = """
      {"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"matryoshka_dims":[8,16],
       "prompt_names":["query","passage"],"task_names":["nl2code","code2code"]}
      """
    try Data(encoder.utf8).write(to: config)
    expect(
      ModelCatalog.inferModelKind(
        modelDir: dir, displayName: "encoder", slug: nil, fileManager: .default)) == .embedding
    try writeConfig(
      dir, value: CatalogConfigFixture(architectures: ["Qwen2ForCausalLM"], modelType: "qwen2"))
    expect(
      ModelCatalog.inferModelKind(
        modelDir: dir, displayName: "embedding", slug: nil, fileManager: .default)) == .chat
  }

  func testNameHeuristicEmbed() throws {
    let dir = try tempModelDir()
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "custom"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "foo-embed-bar", slug: nil, fileManager: .default)
    expect(kind) == .embedding
  }

  func testNameHeuristicBge() throws {
    let dir = try tempModelDir()
    try writeConfig(dir, value: CatalogConfigFixture(modelType: "custom"))
    let kind = ModelCatalog.inferModelKind(
      modelDir: dir, displayName: "model-x", slug: "org/bge-small", fileManager: .default)
    expect(kind) == .embedding
  }
}

private struct EmptyJSONFixture: Encodable {}

private struct CatalogConfigFixture: Encodable {
  let architectures: [String]?
  let modelType: String?

  init(
    architectures: [String]? = nil,
    modelType: String? = nil
  ) {
    self.architectures = architectures
    self.modelType = modelType
  }

  enum CodingKeys: String, CodingKey {
    case architectures
    case modelType = "model_type"
  }
}
