//
//  InklingDraftTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import SwiftLMRuntime
import XCTest

final class InklingDraftTests: XCTestCase {
  private let model = """
    {"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"],
     "text_config":{"model_type":"inkling2_loop_text","model_max_length":128,"dtype":"float32",
     "hidden_size":64,"num_hidden_layers":6,"vocab_size":50,"unpadded_vocab_size":48,
     "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"sliding_window_size":8,
     "local_layer_ids":[0,1,2,4],"d_rel":8,"rel_extent":16,"log_scaling_n_floor":4,
     "log_scaling_alpha":0.1,"rms_norm_eps":1e-6,"qk_l2_clip_threshold":22.6,"rel_l2_clip_threshold":8,
     "sconv_kernel_size":4,"n_layers_per_attn_res_block":2,"n_routed_experts":4,
     "num_experts_per_tok":2,"intermediate_size":32,"route_scale":2,"final_logit_softcapping":30,
     "loop_config":{"core_start":2,"core_end":4,"num_passes":2,"gate_rank":8,"is_varloop":false}}}
    """
  private let draft = """
    {"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_target_layers":8,
     "num_hidden_layers":1,"layer_types":["sliding_attention"],"vocab_size":50,"dtype":"float32",
     "hidden_size":64,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":1,
     "head_dim":16,"max_position_embeddings":128,"is_causal":false,"sliding_window":4,
     "use_sliding_window":true,"rope_parameters":{"rope_type":"default","rope_theta":10000},
     "rms_norm_eps":1e-6,"dflash_config":{"block_size":4,"mask_token_id":31,
     "target_layer_ids":[0,3,6,8],"conv_kernel_size":2,"conv_group_size":16,
     "selector_rank":8,"selector_top_k":4,"selector_softcap_mode":"after_correction",
     "final_logit_softcapping":30}}
    """

  private func estimate(
    target: String? = nil,
    proposal: String? = nil,
    length: Int? = 32,
    kvBits: Int? = nil,
    options: ChatLoadOptions = .init(draftModel: "/draft", speculation: .dflash2, prefillSize: 8)
  ) throws -> ChatMemoryEstimate {
    try ChatMemoryEstimate.estimate(
      metadata: Data((target ?? model).utf8),
      modelBytes: 1_000_000,
      contextLength: length,
      options: options,
      draftBytes: 300_000,
      draftMetadata: Data((proposal ?? draft).utf8),
      kvBits: kvBits)
  }

  func testInklingCountsVisitsRewindRowsAndConvolutionHistory() throws {
    let result = try estimate()
    // The loop adds a second visit to one sliding layer and one full layer.
    let attention: Int64 = (5 * (8 + 3 + 7) + 3 * 256) * 2 * 2 * 32 * 4
    let convolution: Int64 = 8 * (8 + 3 + 3) * 4 * 64 * 4
    expect(result.cacheBytes) == attention + convolution
    expect(result.draftCacheBytes) == 4 * 2 * 16 * 4
    expect(result.promptSnapshotBytes) == nil
    expect(result.contextLength) == 32
    expect(try self.estimate(length: nil).contextLength) == 128
    let wide = draft.replacingOccurrences(of: #""block_size":4"#, with: #""block_size":8"#)
    let wider = try estimate(proposal: wide)
    expect(wider.cacheBytes - result.cacheBytes) == 5 * 4 * 2 * 2 * 32 * 4
    expect(wider.decodeBytes) > result.decodeBytes
  }

  func testInklingRejectsIncompatibleDraftAndCacheOptions() throws {
    for (key, replacement) in [
      ("[0,3,6,8]", "[0,6,3,8]"), ("[0,3,6,8]", "[0,3,6,9]"), ("[0,3,6,8]", "[0,3,6,7]"),
      ("after_correction", "before_correction"),
      (#""vocab_size":50"#, #""vocab_size":48"#),
      (#""mask_token_id":31"#, #""mask_token_id":48"#),
      (#""num_target_layers":8"#, #""num_target_layers":6"#),
      (#""selector_top_k":4"#, #""selector_top_k":49"#),
      (#""block_size":4"#, #""block_size":65"#),
      (#""final_logit_softcapping":30"#, #""final_logit_softcapping":15"#),
    ] {
      let invalid = draft.replacingOccurrences(of: key, with: replacement)
      expect(try self.estimate(proposal: invalid)).to(throwError(), description: replacement)
    }
    expect(try self.estimate(length: 129)).to(throwError())
    // A request must not override the native cache, even at its current precision.
    let native = try estimate().kvBits
    expect(try self.estimate(kvBits: native)).to(throwError())
    expect(try self.estimate(kvBits: 4)).to(throwError())
    let variable = model.replacingOccurrences(of: "false", with: "true")
    expect(try self.estimate(target: variable)).to(throwError())
    for settings in [
      ChatLoadOptions(speculation: .dflash2, parallel: 2),
      .init(draftModel: "/draft", speculation: .dflash2, preemption: true),
      .init(speculation: .dflash2, promptCacheDiskMB: 4),
      .init(speculation: .dflash2, kvBits: .four),
      .init(speculation: .dflash2, streamExperts: true), .init(speculation: .dflash),
    ] {
      expect(try self.estimate(options: settings)).to(throwError())
    }
  }

  func testInklingAutomaticPairingRequiresTheReleasedLoop() throws {
    let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let file = directory.appendingPathComponent("config.json")
    let descriptor = ModelDescriptor(
      id: "fixture", displayName: "fixture", path: directory.path, sizeBytes: 500)
    try Data(model.utf8).write(to: file)
    expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor)).to(throwError())
    let released = """
      {"model_type":"inkling2_loop","architectures":["Inkling2LoopForConditionalGeneration"],
       "text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,
       "hidden_size":2304,"num_hidden_layers":24,"vocab_size":201024,"unpadded_vocab_size":200058,
       "num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,
       "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
       "d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
       "qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8,"sconv_kernel_size":4,
       "n_layers_per_attn_res_block":6,"n_routed_experts":128,"num_experts_per_tok":8,
       "intermediate_size":1152,"final_logit_softcapping":30,"loop_config":{
          "core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}}}
      """
    try Data(released.utf8).write(to: file)
    expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor))
      == "incoai/Inkling-2-Mini-DFlash2"
    for (key, value) in [("200058", "201024"), ("1048576", "65536"), ("2304", "2048")] {
      try Data(released.replacingOccurrences(of: key, with: value).utf8).write(to: file)
      expect(try ChatMemoryEstimate.defaultDFlash2Draft(for: descriptor)).to(throwError())
    }
  }
}
