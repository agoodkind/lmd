//
//  NativeMTPSnapshotLoadTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

@testable import SwiftLMControl

final class NativeMTPSnapshotLoadTests: XCTestCase {
  private let text = """
    {"model_type":"qwen3_5_text","hidden_size":16,"num_hidden_layers":2,"vocab_size":288,
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"intermediate_size":32,
     "full_attention_interval":1,"mtp_num_hidden_layers":1}
    """

  func testAdmitsSerialNativeMTPWithEmbeddedFullAttentionAndDiskQuota() throws {
    let path = try checkpoint()
    let target = descriptor(path)
    let options = ChatLoadOptions(speculation: .mtp, promptCacheDiskMB: 8)
    let config = try load(target, options)
    expect(config.chat?.swiftLMArguments(for: target.path)) == [
      "--mtp", "--prompt-cache-disk-mb", "8",
    ]
    expect(config.draftBytes) == nil
    for turbo in [true, false] {
      let concurrent = ChatLoadOptions(
        speculation: .mtp, turboKV: turbo, promptCacheDiskMB: 8, parallel: 2)
      expect(try self.load(target, concurrent).chat?.parallel) == 2
    }
    let compressed = ChatLoadOptions(speculation: .mtp, turboKV: true, promptCacheDiskMB: 8)
    let restored = try load(target, compressed)
    expect(restored.chat?.swiftLMArguments(for: target.path)) == [
      "--mtp", "--turbo-kv", "--prompt-cache-disk-mb", "8",
    ]

    let wrapped = #"{"model_type":"qwen3_5","text_config":"# + text + "}"
    try Data(wrapped.utf8).write(to: path.appendingPathComponent("config.json"))
    let vision = descriptor(path, capabilities: .init(vision: true))
    let textOnly = ChatLoadOptions(languageOnly: true, speculation: .mtp, promptCacheDiskMB: 8)
    expect(try self.load(vision, textOnly).chat?.swiftLMArguments(for: vision.path)) == [
      "--no-vision", "--mtp", "--prompt-cache-disk-mb", "8",
    ]
    expect(try self.load(vision, options)).to(throwError(errorType: BrokerError.self))
  }

  func testRejectsHybridMetadataAndMissingEmbeddedHead() throws {
    let path = try checkpoint()
    let target = descriptor(path)
    let options = ChatLoadOptions(speculation: .mtp, promptCacheDiskMB: 8)
    let settings = path.appendingPathComponent("config.json")
    for (key, value) in [
      (#""full_attention_interval":1"#, #""full_attention_interval":2"#),
      (#""mtp_num_hidden_layers":1"#, #""mtp_num_hidden_layers":0"#),
      (#""mtp_num_hidden_layers":1"#, #""mtp_num_hidden_layers":2"#),
      ("qwen3_5_text", "qwen3_5_moe"),
      ("qwen3_5_text", "qwen3_8_text"),
    ] {
      try Data(text.replacingOccurrences(of: key, with: value).utf8).write(to: settings)
      expect(try self.load(target, options)).to(throwError(errorType: BrokerError.self))
    }
    try Data(text.utf8).write(to: settings)
    let header = #"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#
    try writeWeights(header, bytes: 2, to: path)
    expect(try self.load(target, options)).to(throwError(errorType: BrokerError.self))
  }

  func testRejectsIncompatibleMTPDiskSettingsAndGGUF() throws {
    let path = try checkpoint()
    let target = descriptor(path)
    let options = ChatLoadOptions(speculation: .mtp, promptCacheDiskMB: 8)
    expect(try self.load(target, options, context: 128)).to(throwError(errorType: BrokerError.self))
    let gguf = descriptor(path.appendingPathComponent("target.gguf"))
    expect(try self.load(gguf, options)).to(throwError(errorType: BrokerError.self))
    for incompatible in [
      ChatLoadOptions(draftModel: "assistant", speculation: .mtp, promptCacheDiskMB: 8),
      .init(speculation: .mtp, promptCacheDiskMB: 8, preemption: true),
      .init(speculation: .mtp, streamExperts: true, promptCacheDiskMB: 8),
      .init(speculation: .mtp, kvBits: .four, promptCacheDiskMB: 8),
      .init(speculation: .mtp, kvFormat: .nvfp4, promptCacheDiskMB: 8),
      .init(speculation: .mtp, stateFormat: .bf16, promptCacheDiskMB: 8),
      .init(speculation: .mtp, recurrentSnapshot: .int8, promptCacheDiskMB: 8),
      .init(prefillBackend: .coreML, speculation: .mtp, promptCacheDiskMB: 8),
      .init(adapter: "/adapter", speculation: .mtp, promptCacheDiskMB: 8),
      .init(speculation: .mtp, activeKVDiskMB: 8, promptCacheDiskMB: 8),
      .init(speculation: .mtp, promptCacheDiskMB: 8, prefillSize: 1),
    ] {
      expect(try self.load(target, incompatible)).to(throwError(errorType: BrokerError.self))
    }
    let ordinary = ChatLoadOptions(speculation: .mtp, promptCacheDiskMB: 0)
    expect(try self.load(gguf, ordinary).chat?.speculation) == .mtp
  }

  private func load(
    _ target: ModelDescriptor, _ options: ChatLoadOptions, context: Int? = nil
  ) throws -> ModelLoadConfig {
    try ModelLoadRequest(model: target.id, contextLength: context, chat: options).resolvedConfig(
      for: target,
      maxParallel: 2,
      resolve: { _ in
        fail("Native MTP snapshot validation must precede external draft resolution.")
        return nil
      },
      sameTokenizer: { _, _ in false })
  }

  private func descriptor(_ path: URL, capabilities: ModelCapabilities = .textOnly)
    -> ModelDescriptor
  {
    ModelDescriptor(
      id: "target", displayName: "Target", path: path.path, capabilities: capabilities)
  }

  private func checkpoint() throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    try Data(text.utf8).write(to: directory.appendingPathComponent("config.json"))
    for name in ["tokenizer.json", "tokenizer_config.json"] {
      try Data("{}".utf8).write(to: directory.appendingPathComponent(name))
    }
    let header = """
      {"__metadata__":null,"mtp.fc.weight":{"dtype":"BF16","shape":[16,32],"data_offsets":[0,1024]},
       "mtp.layers.0.self_attn.q_proj.weight":{
         "dtype":"BF16","shape":[16,16],"data_offsets":[1024,1536]}}
      """
    try writeWeights(header, bytes: 1_536, to: directory)
    return directory
  }

  private func writeWeights(_ json: String, bytes: Int, to directory: URL) throws {
    let header = Data(json.utf8)
    let length = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    try (length + header + Data(count: bytes)).write(
      to: directory.appendingPathComponent("model.safetensors"))
  }
}
