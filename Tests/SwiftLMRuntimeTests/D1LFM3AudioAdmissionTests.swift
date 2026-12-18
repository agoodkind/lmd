//
//  D1LFM3AudioAdmissionTests.swift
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

final class D1LFM3AudioAdmissionTests: XCTestCase {
  private static let bytes: Int64 = 1_048_576
  private static let context = 256
  private let metadata = """
    {"model_type":"lfm3_omni","architectures":["D1Model"],"audio_token_id":303,
     "auto_map":{"AutoModel":"modeling_d1_lfm3_omni.D1Model"},
     "d1_attention":"set","d1_codes":2,"d1_set_size":2,"tie_word_embeddings":true,
     "text_config":{"model_type":"lfm3","hidden_size":4,"vocab_size":320,
       "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,
       "layer_types":["full_attention"],"intermediate_size":8,"use_sandwich_norm":false,
       "max_position_embeddings":256},
     "audio_encoder_config":{"model_type":"lfm3_omni_encoder","conv_channels":2,
       "hidden_size":4,"num_mel_bins":16,"sliding_window":2,
       "text_config":{"model_type":"lfm2","hidden_size":4,"vocab_size":2,
         "num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,
         "norm_eps":0.00001,"intermediate_size":8,"block_auto_adjust_ff_dim":false,
         "layer_types":["conv"]}}}
    """
  private let processor = """
    {"processor_class":"Lfm3OmniProcessor","audio_token":"<|audio|>","audio_markers":true,
     "vision_start_token":"<|vision_start|>","vision_end_token":"<|vision_end|>",
     "feature_extractor":{"feature_extractor_type":"Lfm3OmniFeatureExtractor",
       "feature_size":16,"sampling_rate":16000,"n_fft":400,"win_length":400,"hop_length":160,
       "log_floor":-12.0,"normalization_offset":4.0,"normalization_divisor":4.0,"encoder_stride":8,
       "padding_side":"right","padding_value":0.0,"return_attention_mask":true}}
    """
  private let tokenizer = """
    {"added_tokens":[{"id":302,"content":"<|vision_start|>","special":true},
      {"id":303,"content":"<|audio|>","special":true},
      {"id":304,"content":"<|vision_end|>","special":true}]}
    """

  func testLFM3OmniAdmissionRequiresValidProcessorAndReservedMarkers() throws {
    let directory = try fixture()
    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: directory.path, kind: .chat, fileManager: .default)
    expect(capabilities) == ModelCapabilities(audio: true)
    let normal = try estimate(directory)
    let plain = try estimate(directory, options: ChatLoadOptions(languageOnly: true))
    expect(normal.prefillBytes) > plain.prefillBytes
    expect(normal.contextLength) == Self.context
    expect(normal.cacheBytes) == 0
    expect(normal.totalBytes) == Self.bytes + normal.prefillBytes

    try Data(tokenizer.replacingOccurrences(of: #""id":303"#, with: #""id":304"#).utf8)
      .write(to: directory.appendingPathComponent("tokenizer.json"))
    try rejects(directory)
    try Data(tokenizer.utf8).write(to: directory.appendingPathComponent("tokenizer.json"))
    try Data(
      processor.replacingOccurrences(of: #""hop_length":160"#, with: #""hop_length":80"#).utf8
    )
    .write(to: directory.appendingPathComponent("processor_config.json"))
    try rejects(directory)
  }

  private func fixture() throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    for (file, content) in [
      ("config.json", metadata), ("processor_config.json", processor),
      ("tokenizer.json", tokenizer), ("model.safetensors", "reduced fixture placeholder"),
    ] {
      try Data(content.utf8).write(to: directory.appendingPathComponent(file))
    }
    return directory
  }

  private func estimate(_ directory: URL, options: ChatLoadOptions? = nil) throws
    -> ChatMemoryEstimate
  {
    try XCTUnwrap(
      ChatMemoryEstimate.estimateD1(
        directory: directory, modelBytes: Self.bytes, contextLength: nil, options: options))
  }

  private func rejects(_ directory: URL) throws {
    let capabilities = ModelCatalog.inferModelCapabilities(
      modelDir: directory.path, kind: .chat, fileManager: .default)
    expect(capabilities.audio) == false
    expect(
      try ChatMemoryEstimate.estimateD1(
        directory: directory,
        modelBytes: Self.bytes,
        contextLength: nil,
        options: nil
      )
    ).to(throwError())
  }
}
