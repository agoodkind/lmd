//
//  ExpertMemoryEstimateTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class ExpertMemoryEstimateTests: XCTestCase {
  private func storage(_ stream: Int64 = 900, workspace: Int64 = 200) throws
    -> ChatMemoryEstimate.ExpertStorage
  {
    let data = Data(
      """
      {"streamed_bytes":\(stream),"cache_limit_bytes":100,"workspace_bytes":\(workspace)}
      """.utf8)
    return try JSONDecoder().decode(ChatMemoryEstimate.ExpertStorage.self, from: data)
  }

  private func adapterTarget(in folder: URL) throws -> ModelDescriptor {
    let target = folder.appendingPathComponent("target")
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false)
    let config = Data(
      """
      {"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":1,"vocab_size":128,"intermediate_size":128,"dtype":"float16"}
      """.utf8)
    try config.write(to: target.appendingPathComponent("config.json"))
    let header = Data(
      """
      {
        "model.layers.0.self_attn.v_proj.weight":{
          "dtype":"F16","shape":[32,64],"data_offsets":[0,4096]}
      }
      """.utf8)
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: 4_096))
    try file.write(to: target.appendingPathComponent("model.safetensors"))
    return ModelDescriptor(id: "tiny", displayName: "tiny", path: target.path, sizeBytes: 4_096)
  }

  func testAdapterRevisionChangesTheServerArgumentsAndMemoryReservation() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let options = ChatLoadOptions(adapter: folder.path)
    let model = try adapterTarget(in: folder)
    let base = try ChatMemoryEstimate.estimate(
      metadata: Data(contentsOf: folder.appendingPathComponent("target/config.json")),
      modelBytes: model.sizeBytes,
      contextLength: 16)
    let settings = Data(#"{"lora_parameters":{"rank":1,"scale":1}}"#.utf8)
    try settings.write(to: folder.appendingPathComponent("adapter_config.json"))
    let header = Data(
      """
      {
        "model.layers.0.self_attn.v_proj.lora_a":{"dtype":"F32","shape":[64,1],"data_offsets":[0,256]},
        "model.layers.0.self_attn.v_proj.lora_b":{"dtype":"F32","shape":[1,32],"data_offsets":[256,384]}
      }
      """.utf8)
    var file = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    file.append(header)
    file.append(Data(count: 384))
    let weights = folder.appendingPathComponent("adapters.safetensors")
    try file.write(to: weights)
    var config = ModelLoadConfig(chat: options, memoryEstimate: base)
    try config.resolveAdapter(for: model)
    let digest = try XCTUnwrap(config.chat?.adapterDigest)
    let arguments = [
      "--adapter", folder.resolvingSymlinksInPath().path, "--adapter-digest", digest,
    ]
    expect(config.chat?.swiftLMArguments(for: model.path)) == arguments
    expect(config.normalized(for: .chat).weightBytes(for: model)) == 4_480
    // Each token adds a rank-one activation and 32 output values in FP32.
    expect(config.reservationBytes(for: model)) == base.totalBytes + 384 + 16 * 33 * 4
    file[file.count - 1] = 1
    try file.write(to: weights)
    var stale = ModelLoadConfig(chat: config.chat)
    expect { try stale.resolveAdapter(for: model) }.to(throwError())
    var fresh = ModelLoadConfig(chat: options)
    try fresh.resolveAdapter(for: model)
    expect(fresh.chat?.adapterDigest) != digest
  }

  func testAffineHistoryIncludesScaleAndBiasForEachHeadGroup() throws {
    let dense = ChatMemoryFixtures.dense
    let four = try ChatMemoryEstimate.estimate(
      metadata: dense, modelBytes: 1, contextLength: nil, kvBits: 4, activeTokens: 257)
    let eight = try ChatMemoryEstimate.estimate(
      metadata: dense, modelBytes: 1, contextLength: nil, kvBits: 8, activeTokens: 257)
    expect(four.cacheBytes) == 40_960
    expect(eight.cacheBytes) == 73_728
    let loaded = try ChatMemoryEstimate.estimate(
      metadata: dense,
      modelBytes: 1,
      contextLength: nil,
      options: ChatLoadOptions(kvBits: .four, promptCacheEntries: 2),
      activeTokens: 257)
    expect(loaded.cacheBytes) == eight.cacheBytes
    expect(loaded.kvBits) == 8
    expect(four.promptSnapshotBytes) == 20_480
    expect(eight.promptSnapshotBytes) == 36_864
    expect(loaded.promptSnapshotBytes) == 73_728
    let uneven = try ChatMemoryEstimate.estimate(
      metadata: dense,
      modelBytes: 1,
      contextLength: nil,
      options: ChatLoadOptions(kvBits: .four, prefillSize: 384),
      activeTokens: 1_024)
    // A 1,001-token prompt grows the cache by chunks of 334, 334 and 332 before decode.
    expect(uneven.cacheBytes) >= 1_180 * 144
    expect(uneven.promptSnapshotBytes) == 1_023 * 144
  }

  func testINT8DiskSnapshotsRequireRecurrentLayers() throws {
    let options = ChatLoadOptions(recurrentSnapshot: .int8, promptCacheDiskMB: 1)
    func estimate(_ metadata: Data) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata, modelBytes: 1, contextLength: 512, options: options)
    }
    expect(try estimate(ChatMemoryFixtures.dense)).to(throwError())
    let compressed = try estimate(ChatMemoryFixtures.hybrid)
    let exact = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid, modelBytes: 1, contextLength: 512)
    expect(compressed.cacheBytes) == exact.cacheBytes
  }

  func testTurboQuantRejectsIndexedAttentionBeforeAdmission() throws {
    let options = ChatLoadOptions(turboKVBits: .twoAndHalf)
    let experimental = Data(#"{"model_type":"qwen4exp"}"#.utf8)
    for metadata in [ChatMemoryFixtures.hybrid, experimental] {
      expect {
        try ChatMemoryEstimate.estimate(
          metadata: metadata, modelBytes: 1, contextLength: nil, options: options)
      }.to(
        throwError(
          ChatMemoryEstimate.EstimationError.invalid(
            "Disable cache compression for Qwen4 indexer history.")))
    }
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.dense, modelBytes: 1, contextLength: nil, options: options)
    expect(estimate.modelBytes) == 1
  }

  func testDenseContextReservesRetainedAndOverlappingAttentionBuffers() throws {
    let metadata = Data(
      """
      {"model_type":"qwen2","hidden_size":512,"num_hidden_layers":2,"num_attention_heads":8,
       "num_key_value_heads":8,"vocab_size":288,"intermediate_size":1024,"dtype":"float16"}
      """.utf8)
    func estimate(entries: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata,
        modelBytes: 11_097_058,
        contextLength: 12_288,
        options: ChatLoadOptions(promptCacheEntries: entries, prefillSize: 128))
    }
    let single = try estimate(entries: 1)
    let double = try estimate(entries: 2)
    // Each K/V tensor occupies 12 MiB. A second entry keeps four more tensors.
    expect(double.totalBytes - single.totalBytes) == 50_331_648
    expect(single.totalBytes) >= 159_316_612
  }

  func testSpecPrefillBudgetsDraftLookaheadAndChecksVocabulary() throws {
    func metadata(_ count: Int) -> Data {
      Data(
        """
        {"model_type":"qwen2","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":2,
         "num_key_value_heads":1,"vocab_size":\(count),"intermediate_size":128,
         "dtype":"float16","max_position_embeddings":16384}
        """.utf8)
    }
    let options = ChatLoadOptions(prefillBackend: .specPrefill, draftModel: "draft", prefillSize: 8)
    func estimate(_ count: Int, limit: Int) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: metadata(128),
        modelBytes: 1_000,
        contextLength: limit,
        options: options,
        draftBytes: 500,
        draftMetadata: metadata(count))
    }
    let result = try estimate(128, limit: 10_240)
    // The draft needs one more 256-token page for its eight lookahead steps.
    expect(result.cacheBytes) == 10_240 * 256
    expect(result.promptSnapshotBytes) == 10_239 * 256
    expect(result.historySnapshotBytes) == 256
    expect(result.draftCacheBytes) == 10_496 * 256
    expect(result.prefillBytes) > 10_240 * 2 * 8 * 4
    expect(try estimate(129, limit: 10_240)).to(throwError())
    expect(try estimate(128, limit: 8_193)).to(throwError())
  }

  func testGGUFReservesRowDecodingForEachSlotAtTheCurrentBatchWidth() throws {
    let workspace = ChatMemoryEstimate.GGUFWorkspace(
      float32Attention: false,
      float32Output: false,
      outputCasts: 0,
      layerCasts: 0,
      image: nil
    ) { tokens in
      tokens * 1_024
    }
    let estimate = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.dense,
      modelBytes: 1_000,
      contextLength: 17,
      gguf: workspace,
      options: ChatLoadOptions(prefillSize: 4, parallel: 2))
    // Each slot keeps a 128-byte FP16 activation alongside each decoded row.
    expect(estimate.prefillBytes) == 9_216
    expect(estimate.decodeBytes) == 2_304
    expect(estimate.totalBytes) == 1_000 + estimate.cacheBytes + estimate.prefillBytes
  }

  func testFullAttentionExpertsRetainPromptsWithoutRecurrentCheckpoints() throws {
    let metadata = Data(
      """
      {"model_type":"qwen3_5_moe","hidden_size":16,"num_hidden_layers":1,
       "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"dtype":"float32",
       "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":8,
       "shared_expert_intermediate_size":8,"layer_types":["full_attention"],"vocab_size":128}
      """.utf8)
    let resident = try ChatMemoryEstimate.estimateOrdinary(
      metadata: metadata,
      modelBytes: 1_000,
      contextLength: 128,
      gguf: nil,
      options: ChatLoadOptions(streamExperts: true, promptCacheEntries: 2))
    expect(resident.promptSnapshotBytes) == 2 * 127 * 2 * 8 * 4
  }

  func testStreamedExpertPrefillIncludesEachChunkAndItsConcatenatedOutput() throws {
    let metadata = ChatMemoryFixtures.hybrid
    let options = ChatLoadOptions(streamExperts: true, prefillSize: 128)
    let resident = try ChatMemoryEstimate.estimate(
      metadata: metadata, modelBytes: 1_000, contextLength: 65)
    let streamed = try ChatMemoryEstimate.estimateStreaming(
      metadata: metadata, modelBytes: 1_000, contextLength: 65, options: options
    ) {
      try self.storage()
    }
    expect(streamed.prefillBytes - resident.prefillBytes) == 65 * 16 * 4 * 2
    expect(streamed.decodeBytes) == resident.decodeBytes
  }

  func testGGUFDoesNotDiscountRoutedFileBytesFromDecodedResidentWeights() throws {
    let resident = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid, modelBytes: 1_000, contextLength: 9)
    let storage = try storage(2_000)
    let estimate = try resident.includingExperts(storage)
    expect(estimate.modelBytes) == 1_000
    expect(estimate.totalBytes) == resident.totalBytes + 100 + 200
    expect(estimate.expertStreaming) == storage
    expect(estimate.promptSnapshotBytes) == resident.promptSnapshotBytes
  }

  func testOnlyStreamedTensorBytesLeaveTheResidentBudget() throws {
    let options = ChatLoadOptions(streamExperts: true, promptCacheEntries: 2)
    let target = ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny", sizeBytes: 1_000)
    let ordinary = try ChatMemoryEstimate.estimate(
      metadata: ChatMemoryFixtures.hybrid, modelBytes: target.sizeBytes, contextLength: 9)
    let streamed = try ChatMemoryEstimate.estimateStreaming(
      metadata: ChatMemoryFixtures.hybrid,
      modelBytes: target.sizeBytes,
      contextLength: 9,
      options: options
    ) {
      try self.storage()
    }
    expect(streamed.modelBytes) == 100
    expect(streamed.cacheBytes) == ordinary.cacheBytes
    expect(streamed.prefillBytes) == ordinary.prefillBytes
    expect(streamed.decodeBytes) == ordinary.decodeBytes
    // Each prompt saves eight 64-byte rows and 840 bytes of recurrent state.
    expect(streamed.promptSnapshotBytes) == 2_704
    expect(streamed.historySnapshotBytes) == 6_720
    // The ordinary load already includes one entry. Streaming adds a second.
    let extra = (2_704 + 6_720) / 2
    let expected = ordinary.totalBytes - 900 + 100 + 200 + Int64(extra)
    let config = ModelLoadConfig(chat: options, memoryEstimate: streamed)
    expect(config.reservationBytes(for: target)) == expected
    expect(config.chatContextLength) == 9
    let data = try JSONEncoder().encode(config)
    let restored = try JSONDecoder().decode(ModelLoadConfig.self, from: data)
    expect(restored) == config
    expect(restored.memoryEstimate?.expertStreaming?.workspaceBytes) == 200
  }

  func testStreamingRequiresAValidLayoutAndContextBudget() throws {
    let options = ChatLoadOptions(streamExperts: true)
    expect(
      try ChatMemoryEstimate.estimate(
        metadata: ChatMemoryFixtures.hybrid, modelBytes: 1_000, contextLength: 9, options: options)
    ).to(throwError())
    func estimate(
      _ metadata: Data, _ storage: ChatMemoryEstimate.ExpertStorage, _ length: Int?
    ) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimateStreaming(
        metadata: metadata,
        modelBytes: 1_000,
        contextLength: length,
        options: options
      ) {
        storage
      }
    }
    let plan = try storage()
    expect(try estimate(ChatMemoryFixtures.hybrid, plan, nil)).to(throwError())
    expect(try estimate(ChatMemoryFixtures.dense, plan, 9)).to(throwError())
    let excessive = try storage(1_001)
    expect(try estimate(ChatMemoryFixtures.hybrid, excessive, 9)).to(throwError())
    let overflow = try storage(workspace: .max)
    expect(try estimate(ChatMemoryFixtures.hybrid, overflow, 9)).to(throwError())
  }
}
