//
//  UnlimitedOCRAdmissionTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMRuntime

final class UnlimitedOCRAdmissionTests: XCTestCase {
  func testCatalogAndAdmissionDistinguishAbsoluteContextFromGeneratedWindow() throws {
    let (directory, metadata) = try fixture()
    let kind = ModelCatalog.inferModelKind(
      modelDir: directory.path, displayName: "ocr-embedding", slug: nil, fileManager: .default)
    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: directory.path, kind: kind, fileManager: .default)
    expect(kind) == .chat
    expect(capabilities) == ModelCapabilities(text: false, vision: true)
    let model = ModelDescriptor(
      id: directory.path,
      displayName: "fixture",
      path: directory.path,
      sizeBytes: 2,
      kind: kind,
      capabilities: capabilities)
    let estimate = try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    expect(estimate.contextLength) == 32_768
    expect(estimate.cacheBytes) == 2 * 33_024 * 2 * 8 * 2 * 4
    expect(estimate.prefillBytes) > estimate.decodeBytes

    let requestedContext = 256
    let bounded = try ChatMemoryEstimate.estimateMLX(
      model: model,
      config: .init(contextLength: requestedContext),
      metadata: metadata,
      draftMetadata: nil)
    expect(bounded.cacheBytes) == 2 * 512 * 2 * 8 * 2 * 4

    expect {
      try ChatMemoryEstimate.estimateMLX(
        model: model,
        config: .init(chat: .init(parallel: 2)),
        metadata: metadata,
        draftMetadata: nil)
    }.to(throwError())
  }

  func testAdmissionReservesCropWorkspaceWithoutReducingThePromptCache() throws {
    let (base, _) = try fixture()
    let (cropped, _) = try fixture(crops: true)
    func estimate(_ directory: URL) throws -> ChatMemoryEstimate {
      let model = ModelDescriptor(
        id: directory.path,
        displayName: "fixture",
        path: directory.path,
        sizeBytes: 2,
        kind: .chat,
        capabilities: .init(text: false, vision: true))
      return try XCTUnwrap(ChatMemoryEstimate.defaultMLX(model))
    }
    let ordinary = try estimate(base)
    let localCrops = try estimate(cropped)
    let twoRGBFloatTiles = 2 * 64 * 64 * 3 * 4
    expect(localCrops.contextLength) == ordinary.contextLength
    expect(localCrops.cacheBytes) == ordinary.cacheBytes
    expect(localCrops.prefillBytes - ordinary.prefillBytes) >= Int64(twoRGBFloatTiles)
    expect(localCrops.totalBytes) > ordinary.totalBytes
  }

  private func fixture(crops: Bool = false) throws -> (URL, Data) {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let config = """
      {"model_type":"unlimited_ocr","architectures":["UnlimitedOCRForCausalLM"],"sliding_window":128,
       "tile_tag":"2D","global_view_pos":"head","image_token_index":500,
       "bos_token_id":0,"eos_token_id":1,"candidate_resolutions":[[128,128]],
       "language_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
         "num_key_value_heads":2,"intermediate_size":32,"vocab_size":512,"bos_token_id":0,
         "eos_token_id":1,"max_position_embeddings":32768,"first_k_dense_replace":1,
         "n_routed_experts":4,"n_shared_experts":1,"num_experts_per_tok":2,
         "moe_intermediate_size":8,"topk_method":"greedy","use_mla":false,
         "kv_lora_rank":null,"q_lora_rank":null,"qk_rope_head_dim":0,"qk_nope_head_dim":0,
         "v_head_dim":8,"sliding_window_size":128},
       "vision_config":{"model_type":"vision","model_name":"deeplip_b_l","image_size":128,
         "width":{"sam_vit_b":{"width":8,"layers":2,"heads":2,"window_size":4,"prompt_embed_dim":8,
           "global_attn_indexes":[1],"downsample_channels":[8,8]},
           "clip-l-14-224":{"width":8,"layers":1,"heads":2,"image_size":28,"patch_size":14}}},
       "projector_config":{"projector_type":"linear","input_dim":16,"n_embed":16}}
      """
    let processor = """
      {"processor_class":"UnlimitedOcrProcessor","candidate_resolutions":[[128,128]],
       "image_token":"<image>","patch_size":16,"downsample_ratio":4,"normalize":true,
       "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"sft_format":"unlimitedocr",
       "add_special_token":false,"mask_prompt":false,"pad_token":"<pad>"}
      """
    let cropMetadata =
      crops
      ? #""crop_to_patches":true,"min_patches":2,"max_patches":2,"tile_size":64,"# : ""
    let image = """
      {"image_processor_type":"UnlimitedOcrImageProcessor","do_convert_rgb":true,
       "do_resize":true,"resample":3,"do_rescale":true,"rescale_factor":0.00392156862745098,
       "do_normalize":true,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
       \(cropMetadata)"background_color":[127,127,127],"size":{"height":128,"width":128}}
      """
    let tokenizer = #"{"added_tokens":[{"id":500,"content":"<image>","special":true}]}"#
    for (name, value) in [
      ("config.json", config), ("processor_config.json", processor),
      ("preprocessor_config.json", image), ("tokenizer.json", tokenizer),
    ] {
      try Data(value.utf8).write(to: directory.appendingPathComponent(name))
    }
    let header = Data(#"{"fixture":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.utf8)
    var size = UInt64(header.count).littleEndian
    var shard = withUnsafeBytes(of: &size) { Data($0) }
    shard.append(header)
    shard.append(Data([0, 0]))
    try shard.write(to: directory.appendingPathComponent("model.safetensors"))
    return (directory, Data(config.utf8))
  }
}
