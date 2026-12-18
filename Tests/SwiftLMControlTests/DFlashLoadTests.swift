//
//  DFlashLoadTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

@testable import SwiftLMControl

extension XCTestCase {
  func draftDirectory(_ names: [String] = []) throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    for name in names {
      let draft = directory.appendingPathComponent(name)
      try FileManager.default.createDirectory(at: draft, withIntermediateDirectories: true)
      try Data([1]).write(to: draft.appendingPathComponent("model.safetensors"))
    }
    return directory
  }
}

// MARK: - DFlashLoadTests

final class DFlashLoadTests: XCTestCase {
  private let model = ModelDescriptor(
    id: "target", displayName: "target", path: "/target.gguf", sizeBytes: 532_517_120)

  private func resolve(
    _ options: ChatLoadOptions, path: String, target: ModelDescriptor? = nil
  ) throws -> ModelLoadConfig {
    let draft = ModelDescriptor(id: "math", displayName: "math", path: path, sizeBytes: 173_050_824)
    let selected = target ?? model
    return try ModelLoadRequest(model: selected.id, chat: options).resolvedConfig(
      for: selected,
      maxParallel: 2,
      resolve: { $0 == draft.id ? draft : nil },
      sameTokenizer: { _, _ in
        fail("DFlash uses the target tokenizer.")
        return false
      })
  }

  func testDFlashResolvesExplicitLocalDraftAndPreservesTheDFlash2Override() throws {
    let data = Data(#"{"draft_model":"math","speculation":"dflash"}"#.utf8)
    let options = try JSONDecoder().decode(ChatLoadOptions.self, from: data)
    let directory = try draftDirectory()
    let shard = directory.appendingPathComponent("model-00001-of-00002.safetensors")
    try Data([1]).write(to: shard)
    let second = ChatLoadOptions(draftModel: "math", speculation: .dflash2)
    let text = ModelDescriptor(id: "text", displayName: "text", path: "/text", sizeBytes: 64)
    expect(try self.resolve(second, path: directory.path, target: text)).to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .invalidRequest
        expect(error.message).to(contain("model.safetensors"))
      })
    expect(try self.resolve(options, path: directory.path)).to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .invalidRequest
      })
    try Data([1]).write(to: directory.appendingPathComponent("model.safetensors"))
    let config = try resolve(options, path: directory.path)
    expect(config.draftBytes) == 173_050_824
    expect(config.chat?.requiresMemoryEstimate) == true
    expect(config.chat?.swiftLMArguments(for: self.model.path)) == [
      "--dflash", "--draft-model", directory.path,
    ]
    let preferred = directory.appendingPathComponent("weights.safetensors")
    try Data().write(to: preferred)
    expect(try self.resolve(options, path: directory.path)).to(throwError())
    expect(try self.resolve(second, path: directory.path, target: text)).to(throwError())
    try Data([1]).write(to: preferred)
    expect(try self.resolve(options, path: directory.path).draftBytes) == 173_050_824
    let override = try resolve(second, path: directory.path, target: text)
    expect(override.chat?.speculation) == .dflash2
    expect(override.chat?.draftModel) == directory.path
    expect(override.draftBytes) == 173_050_824
  }

  func testLocalOrnithOverrideRequiresItsExactMaskOnlyForTheGGUFTarget() throws {
    let root = try draftDirectory(["local"])
    let path = root.appendingPathComponent("local")
    let file = path.appendingPathComponent("mask_embedding.safetensors")
    let draft = ModelDescriptor(
      id: "alias", displayName: "alias", path: path.path, sizeBytes: 9_000)
    let options = ChatLoadOptions(draftModel: draft.id, speculation: .dflash2)
    let request = ModelLoadRequest(model: model.id, chat: options)
    let target = """
      {"model_type":"qwen3_5_moe","hidden_size":3072,"num_hidden_layers":48,"num_attention_heads":32,
       "vocab_size":248320,"num_key_value_heads":2,"head_dim":256,"max_position_embeddings":262144,
       "num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":1024,
       "shared_expert_intermediate_size":1024,"linear_num_value_heads":64,"linear_num_key_heads":16,
       "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
       "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}
      """
    func select(_ metadata: String) throws -> ModelDescriptor? {
      let configuration: (ModelDescriptor) -> Data = { _ in Data(metadata.utf8) }
      return try request.selectDraft(
        for: self.model,
        options: options,
        resolve: { $0 == draft.id ? draft : nil },
        candidates: nil,
        ggufConfiguration: configuration)
    }
    expect(try select(self.targetConfig)) == draft
    expect(try select(target)).to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .invalidRequest
        expect(error.message).to(contain("mask_embedding.safetensors"))
      })
    let header = """
      {"__metadata__":{"format":"pt"},
       "mask_embedding":{"dtype":"BF16","shape":[3072],"data_offsets":[0,6144]}}
      """
    func write(_ json: String, bytes: Int = 6_144) throws {
      let fields = Data(json.utf8)
      let prefix = withUnsafeBytes(of: UInt64(fields.count).littleEndian) { Data($0) }
      try (prefix + fields + Data(count: bytes)).write(to: file)
    }
    for (from, to) in [
      ("BF16", "F16"), ("[3072]", "[1,3072]"), ("[0,6144]", "[1,6144]"),
      ("mask_embedding", "other"), ("__metadata__", "extra"),
    ] {
      try write(header.replacingOccurrences(of: from, with: to))
      expect(try select(target)).to(throwError(), description: to)
    }
    try write(header, bytes: 6_143)
    expect(try select(target)).to(throwError())
    try write(header)
    expect(try select(target)) == draft
    let mlxHeader = header.replacingOccurrences(of: #"{"format":"pt"}"#, with: "null")
    try write(mlxHeader)
    expect(try select(target)) == draft
  }

  func testDFlash2RejectsATargetDirectoryOfferedAsAnExplicitDraft() throws {
    let root = try draftDirectory(["target", "draft"])
    let targetDirectory = root.appendingPathComponent("target")
    let alias = root.appendingPathComponent("alias")
    try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: targetDirectory)
    let target = ModelDescriptor(
      id: "target", displayName: "Target", path: targetDirectory.path, sizeBytes: 64)
    let options = ChatLoadOptions(draftModel: "math", speculation: .dflash2)
    for path in [targetDirectory.path, alias.path] {
      expect(try self.resolve(options, path: path, target: target)).to(
        throwError { (error: BrokerError) in
          expect(error.kind) == .invalidRequest
          expect(error.message).to(contain("separate chat draft model"))
        })
    }
    let draftDirectory = root.appendingPathComponent("draft")
    let config = try resolve(options, path: draftDirectory.path, target: target)
    expect(config.chat?.draftModel) == draftDirectory.path
  }

  private let targetConfig = """
    {"model_type":"qwen3_5_text","hidden_size":16,"vocab_size":32,"num_hidden_layers":4,
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"max_position_embeddings":256}
    """

  private let draftConfig = """
    {"architectures":["DFlashDraftModel"],"model_type":"qwen3","num_target_layers":4,
     "num_hidden_layers":1,"layer_types":["full_attention"],"vocab_size":32,
     "hidden_size":16,"intermediate_size":32,"num_attention_heads":2,
     "num_key_value_heads":1,"head_dim":8,"max_position_embeddings":128,
     "block_size":4,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000000,
     "dflash_config":{"mask_token_id":31,"target_layer_ids":[3,0],"causal_head":false}}
    """

  func testDFlashSelectsOnlyCompatibleLocalDraftUnlessOverridden() throws {
    let root = try draftDirectory()
    func install(_ name: String, _ settings: String, file: String = "model.safetensors") throws {
      let path = root.appendingPathComponent(name)
      try FileManager.default.createDirectory(at: path, withIntermediateDirectories: false)
      try Data(settings.utf8).write(to: path.appendingPathComponent("config.json"))
      try Data([1]).write(to: path.appendingPathComponent(file))
    }
    try install("target", targetConfig)
    try install("unrelated", draftConfig)
    try install("shards", draftConfig, file: "model-00001-of-00002.safetensors")
    try install("wide", draftConfig.replacingOccurrences(of: "16", with: "64"))
    try install("bad-layer", draftConfig.replacingOccurrences(of: "[3,0]", with: "[4,0]"))
    try install("short", draftConfig.replacingOccurrences(of: "128", with: "64"))
    let sliding = draftConfig.replacingOccurrences(of: "full_attention", with: "sliding_attention")
    try install("sliding", sliding)

    func load(length: Int? = 128, override: String? = nil) throws -> ModelLoadConfig {
      var index = ModelCatalog.Index(catalog: ModelCatalog(roots: [root.path]))
      let target = try XCTUnwrap(index.resolve(id: "target"))
      let request = ModelLoadRequest(
        model: target.id,
        contextLength: length,
        chat: .init(draftModel: override, speculation: .dflash))
      return try request.resolvedConfig(
        for: target,
        maxParallel: 1,
        resolve: { index.resolve(id: $0) },
        draftCandidates: {
          if override != nil { fail("An explicit draft bypasses automatic selection.") }
          return index.models
        },
        sameTokenizer: { _, _ in
          fail("DFlash uses the target tokenizer.")
          return false
        })
    }
    let config = try load()
    expect(config.chat?.draftModel) == root.appendingPathComponent("unrelated").path
    expect(config.draftBytes) > 0
    expect(try load(length: nil)).to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .modelNotFound
      })
    try install("second", draftConfig, file: "weights.safetensors")
    expect(try load()).to(
      throwError { (error: BrokerError) in
        expect(error.kind) == .invalidRequest
        expect(error.message).to(contain("--draft-model"))
      })
    let selected = try load(override: "second")
    expect(selected.chat?.draftModel) == root.appendingPathComponent("second").path
    expect(try load(override: "absent")).to(throwError())
  }

  func testResolvesDFlash2WithoutRequiringAStandaloneTokenizer() throws {
    let directory = try draftDirectory()
    let metadata = """
      {"model_type":"qwen4_moe_text","hidden_size":16,"vocab_size":32,
       "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1}
      """
    try Data(metadata.utf8).write(to: directory.appendingPathComponent("config.json"))
    let target = ModelDescriptor(
      id: "tiny", displayName: "tiny", path: directory.path, sizeBytes: 64)
    let local = try draftDirectory(["draft"]).appendingPathComponent("draft")
    let draft = ModelDescriptor(id: "draft", displayName: "draft", path: local.path, sizeBytes: 16)
    let options = ChatLoadOptions(speculation: .dflash2, promptCacheDiskMB: 64)
    let request = ModelLoadRequest(model: target.id, chat: options)
    let config = try request.resolvedConfig(
      for: target,
      maxParallel: 2,
      resolve: { $0 == "incoai/Qwen4-35B-A3B-DFlash2" ? draft : nil },
      sameTokenizer: { _, _ in false }
    )
    expect(config.chat?.swiftLMArguments(for: target.path)) == [
      "--dflash", "--prompt-cache-disk-mb", "64", "--draft-model", draft.path,
    ]
    expect(config.weightBytes(for: target)) == 80
  }

  func testDFlash2RequiresQwen38IdentityAndGeometryUnlessOverridden() throws {
    let directory = try draftDirectory()
    let metadata = """
      {"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":5120,
       "vocab_size":248320,"num_hidden_layers":64,"num_attention_heads":24,
       "num_key_value_heads":4,"head_dim":256,"max_position_embeddings":262144}}
      """
    let file = directory.appendingPathComponent("config.json")
    try Data(metadata.utf8).write(to: file)
    let drafts = try draftDirectory(["incoai/Qwen3.8-27B-DFlash2", "override", "small"])
    func load(_ id: String, slug: String? = nil, override: String? = nil) throws -> ModelLoadConfig
    {
      let target = ModelDescriptor(
        id: id, displayName: "custom", path: directory.path, sizeBytes: 100, slug: slug)
      let options = ChatLoadOptions(
        draftModel: override, speculation: .dflash2, preemption: true)
      return try ModelLoadRequest(model: target.id, chat: options).resolvedConfig(
        for: target,
        maxParallel: 1,
        resolve: { id in
          let path = drafts.appendingPathComponent(id).path
          return ModelDescriptor(id: id, displayName: id, path: path, sizeBytes: 40)
        },
        sameTokenizer: { _, _ in
          fail("DFlash2 uses the target tokenizer.")
          return false
        })
    }
    let converted = "mlx-community/Qwen3.8-27B-8bit"
    let selected = drafts.appendingPathComponent("incoai/Qwen3.8-27B-DFlash2").path
    let automatic = try load(converted)
    expect(automatic.chat?.swiftLMArguments(for: directory.path)) == [
      "--dflash", "--preemption", "--draft-model", selected,
    ]
    expect(automatic.chat?.speculation) == .dflash2
    expect(automatic.draftBytes) == 40
    expect(try load("snapshot", slug: "Qwen/Qwen3.8-27B").chat?.draftModel) == selected
    for ambiguous in ["custom", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.8-27Bigger"] {
      expect(try load(ambiguous)).to(
        throwError { (error: BrokerError) in
          expect(error.kind) == .invalidRequest
          expect(error.message).to(contain("--draft-model"))
        })
      expect(try load(ambiguous, override: "override").chat?.draftModel)
        == drafts.appendingPathComponent("override").path
    }
    for (original, declared) in [("qwen3_5_text", "qwen3_8_text"), (#""qwen3_5""#, #""qwen3_8""#)] {
      let typed = metadata.replacingOccurrences(of: original, with: declared)
      try Data(typed.utf8).write(to: file)
      expect(try load("custom").chat?.draftModel) == selected
    }
    try Data(targetConfig.utf8).write(to: file)
    expect(try load(converted)).to(throwError())
    expect(try load("custom", override: "small").chat?.draftModel)
      == drafts.appendingPathComponent("small").path
  }

  func testDFlashForwardsPreemptionToSwiftLM() throws {
    let directory = try draftDirectory()
    try Data([1]).write(to: directory.appendingPathComponent("weights.safetensors"))
    let options = ChatLoadOptions(draftModel: "math", speculation: .dflash, preemption: true)
    let config = try resolve(options, path: directory.path)
    expect(config.chat?.swiftLMArguments(for: self.model.path)) == [
      "--dflash", "--preemption", "--draft-model", directory.path,
    ]
  }

}

// MARK: - DFlashLoadTests

extension DFlashLoadTests {
  private func visionTarget() throws -> ModelDescriptor {
    let directory = try draftDirectory()
    let config = """
      {"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],
       "image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,
       "video_token_id":248057,"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,
       "vocab_size":248320,"num_hidden_layers":64,"num_attention_heads":24,
       "num_key_value_heads":4,"head_dim":256,"max_position_embeddings":262144},
       "vision_config":{"model_type":"qwen3_5","depth":27,"hidden_size":1152,
       "intermediate_size":4304,"out_hidden_size":5120,"num_heads":16,
       "num_position_embeddings":2304,"patch_size":16,"spatial_merge_size":2,
       "temporal_patch_size":2}}
      """
    try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data([1]).write(to: directory.appendingPathComponent("model.safetensors"))
    return ModelDescriptor(
      id: "mlx-community/Qwen3.8-27B-8bit",
      displayName: "Vision",
      path: directory.path,
      sizeBytes: 100,
      capabilities: ModelCatalog.inferModelCapabilities(
        modelDir: directory.path, kind: .chat, fileManager: .default))
  }

  func testQwen38VisionAliasRequiresProcessorAndTokenizerMarkers() throws {
    let target = try visionTarget()
    let path = URL(fileURLWithPath: target.path)
    let file = path.appendingPathComponent("config.json")
    let source = try String(contentsOf: file, encoding: .utf8)
    let alias = source.replacingOccurrences(of: "qwen3_5", with: "qwen3_8")
      .replacingOccurrences(of: "Qwen3_5", with: "Qwen3_8")
    try Data(alias.utf8).write(to: file)
    func discover() -> ModelCapabilities {
      ModelCatalog.inferModelCapabilities(
        modelDir: target.path, kind: .chat, fileManager: .default)
    }
    let processor = """
      {"processor_class":"Qwen3_8VLProcessor","image_processor_type":"Qwen2VLImageProcessorFast",
       "patch_size":16,"merge_size":2,"temporal_patch_size":2,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}
      """
    let markers = """
      {"added_tokens_decoder":{"248053":{"content":"<|vision_start|>"},
       "248054":{"content":"<|vision_end|>"},"248056":{"content":"<|image_pad|>"},
       "248057":{"content":"<|video_pad|>"}}}
      """
    let tokenizer = path.appendingPathComponent("tokenizer_config.json")
    try Data(markers.utf8).write(to: tokenizer)
    expect(discover()) == .textOnly
    try Data(processor.utf8).write(to: path.appendingPathComponent("preprocessor_config.json"))
    expect(discover().video) == true
    let incompatible = alias.replacingOccurrences(of: "1152", with: "1153")
    try Data(incompatible.utf8).write(to: file)
    expect(discover()) == .textOnly
    try Data(alias.utf8).write(to: file)
    try Data("{}".utf8).write(to: tokenizer)
    expect(discover()) == .textOnly
  }

  func testDenseDFlashPreservesVisionAcrossBrokerAndHostUnlessLanguageOnly() throws {
    let target = try visionTarget()
    let directory = try draftDirectory()
    try Data([1]).write(to: directory.appendingPathComponent("weights.safetensors"))
    let draft = ModelDescriptor(
      id: "incoai/Qwen3.8-27B-DFlash2", displayName: "draft", path: directory.path, sizeBytes: 40)
    func resolve(_ settings: ChatLoadOptions) throws -> ChatLoadOptions {
      let config = try ModelLoadRequest(model: target.id, chat: settings).resolvedConfig(
        for: target,
        maxParallel: 2,
        resolve: { $0 == draft.id || $0 == "math" ? draft : nil },
        sameTokenizer: { _, _ in false })
      let data = try JSONEncoder().encode(XCTUnwrap(config.chat))
      return try JSONDecoder().decode(ChatLoadOptions.self, from: data)
    }
    let automatic = try resolve(.init(speculation: .dflash2))
    expect(automatic.swiftLMArguments(for: target.path)) == [
      "--vision", "--dflash", "--draft-model", directory.path,
    ]
    expect(target.loaded(with: automatic).capabilities.video) == true
    let explicit = try resolve(
      .init(draftModel: "math", speculation: .dflash, promptCacheEntries: 1))
    expect(explicit.swiftLMArguments(for: target.path)) == [
      "--vision", "--dflash", "--draft-model", directory.path, "--prompt-cache-entries", "1",
    ]
    let text = try resolve(.init(languageOnly: true, speculation: .dflash2, preemption: true))
    expect(text.swiftLMArguments(for: target.path)) == [
      "--no-vision", "--dflash", "--preemption", "--draft-model", directory.path,
    ]
    expect(target.loaded(with: text).capabilities) == .textOnly
    for settings in [
      ChatLoadOptions(speculation: .dflash2, preemption: true),
      .init(speculation: .dflash2, parallel: 2), .init(speculation: .dflash2, kvFormat: .int8),
      .init(speculation: .dflash2, stateFormat: .bf16),
      .init(speculation: .dflash2, promptCacheEntries: 2),
      .init(speculation: .dflash2, promptCacheDiskMB: 1),
      .init(draftModel: "math", speculation: .dflash, preemption: true),
    ] {
      expect(try resolve(settings)).to(
        throwError { (error: BrokerError) in
          expect(error.kind) == .invalidRequest
        })
    }
  }

  func testDFlashRequiresASafetensorsDraftAndCompatibleExecutionOptions() throws {
    let directory = try draftDirectory()
    try Data([1]).write(to: directory.appendingPathComponent("weights.safetensors"))
    for settings in [
      ChatLoadOptions(speculation: .dflash),
      .init(draftModel: "math", speculation: .dflash, stateFormat: .bf16, preemption: true),
      .init(draftModel: "math", speculation: .dflash, promptCacheEntries: 1),
      .init(draftModel: "math", speculation: .dflash, promptCacheDiskMB: 1),
    ] {
      expect(try self.resolve(settings, path: directory.path)).to(throwError())
    }
    let options = ChatLoadOptions(draftModel: "math", speculation: .dflash)
    expect(try self.resolve(options, path: "/math.gguf")).to(throwError())
  }
}
