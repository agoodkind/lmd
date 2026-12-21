//
//  FlintDraftTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

@testable import SwiftLMControl

final class FlintDraftTests: XCTestCase {
  private let target = """
    {"model_type":"flint","architectures":["FlintForCausalLM"],
     "vocab_size":64,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":2,
     "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"rms_norm_eps":1e-6,
     "attention_bias":false,"softmax_type":"learnable","hidden_act":"silu",
     "layer_types":["full_attention","sliding_attention"],"no_rope_layer_indices":[0],
     "rope_theta":10000,"use_sliding_window":true,"sliding_window":3,
     "max_position_embeddings":128,"mlp_only_layers":[0],"decoder_sparse_step":1,
     "num_experts":3,"num_experts_per_tok":2,"moe_intermediate_size":16,
     "shared_expert_intermediate_size":16,"router_score_function":"sigmoid",
     "norm_topk_prob":true,"tie_word_embeddings":false,
     "bos_token_id":0,"eos_token_id":[1,3,5,18],"pad_token_id":1,"dtype":"float32"}
    """
  private let draft = """
    {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_target_layers":2,
     "num_hidden_layers":1,"layer_types":["sliding_attention"],"vocab_size":64,
     "hidden_size":32,"intermediate_size":64,"num_attention_heads":2,
     "num_key_value_heads":1,"head_dim":16,"max_position_embeddings":128,
     "is_causal":false,"sliding_window":4,"use_sliding_window":true,"dtype":"float32",
     "rope_parameters":{"rope_type":"default","rope_theta":10000},"rms_norm_eps":0.000001,
     "dflash_config":{"block_size":4,"mask_token_id":31,"target_layer_ids":[0,1],
     "conv_kernel_size":2,"conv_group_size":16,"selector_rank":8,"selector_top_k":4}}
    """

  private func releasedTarget() -> String {
    let full = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]
    let layers = (0..<49).map { full.contains($0) ? #""full_attention""# : #""sliding_attention""# }
    return """
      {"model_type":"flint","architectures":["FlintForCausalLM"],"torch_dtype":"bfloat16",
       "vocab_size":150144,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":49,
       "num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"rms_norm_eps":1e-6,
       "attention_bias":false,"softmax_type":"learnable","hidden_act":"silu",
       "layer_types":[\(layers.joined(separator: ","))],"no_rope_layer_indices":\(full),
       "rope_theta":10000,"use_sliding_window":true,"sliding_window":513,
       "max_position_embeddings":262144,"mlp_only_layers":[0,1],"decoder_sparse_step":1,
       "num_experts":256,"num_experts_per_tok":6,"moe_intermediate_size":512,
       "shared_expert_intermediate_size":1024,"router_score_function":"sigmoid",
       "norm_topk_prob":true,"tie_word_embeddings":false,
       "bos_token_id":150000,"eos_token_id":[150001,150003,150005,150018],"pad_token_id":150001}
      """
  }

  func testFlintDefaultRequiresCompatibleTargetAndAllowsLocalOverride() throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: folder) }
    let file = folder.appendingPathComponent("config.json")
    let model = ModelDescriptor(
      id: "RecursiveSI/flint", displayName: "Flint", path: folder.path, sizeBytes: 100)
    let drafts = try draftDirectory(["incoai/Flint-DFlash2", "small"])
    func load(_ name: String? = nil) throws -> ModelLoadConfig {
      let options = ChatLoadOptions(draftModel: name, speculation: .dflash2)
      return try ModelLoadRequest(model: model.id, chat: options).resolvedConfig(
        for: model,
        maxParallel: 1,
        resolve: { id in
          let path = drafts.appendingPathComponent(id).path
          return ModelDescriptor(id: id, displayName: id, path: path, sizeBytes: 40)
        },
        sameTokenizer: { _, _ in false })
    }
    try Data(releasedTarget().utf8).write(to: file)
    let selected = try load()
    expect(selected.chat?.swiftLMArguments(for: model.path)) == [
      "--dflash", "--draft-model", drafts.appendingPathComponent("incoai/Flint-DFlash2").path,
    ]
    expect(selected.draftBytes) == 40
    for (actual, wrong) in [
      (#""num_attention_heads":32"#, #""num_attention_heads":2"#),
      (#""num_key_value_heads":4"#, #""num_key_value_heads":1"#),
      (#""num_experts":256"#, #""num_experts":128"#),
      (#""sliding_window":513"#, #""sliding_window":512"#),
      (#""rope_theta":10000"#, #""rope_theta":10000000"#),
    ] {
      let changed = releasedTarget().replacingOccurrences(of: actual, with: wrong)
      try Data(changed.utf8).write(to: file)
      expect(try load()).to(throwError(), description: wrong)
    }
    try Data(target.utf8).write(to: file)
    expect(try load()).to(throwError())
    expect(try load("small").chat?.draftModel) == drafts.appendingPathComponent("small").path
    let invalid = releasedTarget().replacingOccurrences(
      of: "FlintForCausalLM", with: "Qwen3ForCausalLM")
    try Data(invalid.utf8).write(to: file)
    expect(try load()).to(throwError())
  }

  private func estimate(
    _ settings: String? = nil,
    options: ChatLoadOptions = .init(draftModel: "/draft", speculation: .dflash2, prefillSize: 8)
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data(target.utf8),
      modelBytes: 100_000,
      contextLength: 64,
      options: options,
      draftBytes: 90_000,
      draftMetadata: Data((settings ?? draft).utf8))
  }

  func testReleasedFlintRequiresTheTrainedDraftSettings() throws {
    let released = """
      {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_target_layers":49,
       "num_hidden_layers":5,"layer_types":["sliding_attention","sliding_attention","sliding_attention",
         "sliding_attention","sliding_attention"],"vocab_size":150144,"hidden_size":2048,
       "intermediate_size":6144,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
       "max_position_embeddings":262144,"is_causal":false,"sliding_window":2048,
       "use_sliding_window":true,"dtype":"bfloat16","rms_norm_eps":0.000001,
       "rope_parameters":{"rope_type":"default","rope_theta":10000},
       "dflash_config":{"block_size":8,"mask_token_id":150019,"target_layer_ids":[5,15,26,36,46],
        "conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}
      """
    func load(_ proposal: String) throws -> ChatMemoryEstimate {
      try ChatMemoryEstimate.estimate(
        metadata: Data(releasedTarget().utf8),
        modelBytes: 10_000_000_000,
        contextLength: 2_048,
        options: .init(draftModel: "/draft", speculation: .dflash2),
        draftBytes: 805_137_472,
        draftMetadata: Data(proposal.utf8))
    }
    expect(try load(released).draftCacheBytes) == 2_048 * 5 * 2 * 8 * 128 * 2
    for (key, value) in [
      (#""block_size":8"#, #""block_size":4"#), (#""rope_theta":10000"#, #""rope_theta":10000000"#),
      ("[5,15,26,36,46]", "[5,15,26,36,47]"), ("150019", "150018"),
    ] {
      let changed = released.replacingOccurrences(of: key, with: value)
      expect(try load(changed)).to(throwError(), description: key)
    }
  }

  func testShortContextReservesWholeSlidingPagesAfterPrefill() throws {
    let metadata = target.replacingOccurrences(
      of: #""sliding_window":3"#, with: #""sliding_window":513"#
    )
    .replacingOccurrences(
      of: #""max_position_embeddings":128"#, with: #""max_position_embeddings":1024"#)
    let proposal = draft.replacingOccurrences(of: #""block_size":4"#, with: #""block_size":8"#)
      .replacingOccurrences(
        of: #""max_position_embeddings":128"#, with: #""max_position_embeddings":1024"#)
    for step in [1, 257] {
      let result = try ChatMemoryEstimate.estimate(
        metadata: Data(metadata.utf8),
        modelBytes: 100_000,
        contextLength: 258,
        options: .init(draftModel: "/draft", speculation: .dflash2, prefillSize: step),
        draftBytes: 90_000,
        draftMetadata: Data(proposal.utf8))
      expect(result.cacheBytes) == (512 + 513) * 2 * 16 * 4
    }
  }

  func testFlintBudgetsOneRewindReservePerSlidingLayer() throws {
    let result = try estimate()
    // One full page and a 3-token window with 3 rewind rows and 7 temporary prompt rows.
    expect(result.cacheBytes) == (256 + 3 + 3 + 7) * 2 * 16 * 4
    expect(result.draftCacheBytes) == 4 * 2 * 16 * 4
    expect(result.kvBits) == 32
    expect(result.parallel) == 1
    let wider = try estimate(
      draft.replacingOccurrences(of: #""block_size":4"#, with: #""block_size":8"#))
    expect(wider.cacheBytes - result.cacheBytes) == 4 * 2 * 16 * 4
    expect(wider.decodeBytes) > result.decodeBytes
    for (valid, invalid) in [
      ("[0,1]", "[0,0]"), ("[0,1]", "[0,2]"), ("[0,1]", "[1,0]"),
      ("DFlash2DraftModel", "DFlashDraftModel"), (#""mask_token_id":31"#, #""mask_token_id":64"#),
      (#""max_position_embeddings":128"#, #""max_position_embeddings":32"#),
      (#""num_target_layers":2"#, #""num_target_layers":3"#),
      (#""hidden_size":32"#, #""hidden_size":64"#),
    ] {
      let changed = draft.replacingOccurrences(of: valid, with: invalid)
      expect(try self.estimate(changed)).to(throwError(), description: invalid)
    }
    for options in [
      ChatLoadOptions(speculation: .dflash2, preemption: true),
      .init(speculation: .dflash2, parallel: 2), .init(speculation: .dflash2, kvBits: .four),
      .init(speculation: .dflash2, promptCacheDiskMB: 1),
      .init(speculation: .dflash2, streamExperts: true),
      .init(speculation: .dflash),
    ] {
      expect(try self.estimate(options: options)).to(throwError())
    }
  }
}
