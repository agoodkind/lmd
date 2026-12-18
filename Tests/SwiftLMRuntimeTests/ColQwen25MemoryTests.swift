//
//  ColQwen25MemoryTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import SwiftLMCore
@testable import SwiftLMRuntime

final class ColQwen25MemoryTests: XCTestCase {
  func testExactReservationAccountsForTextImageWeightsAndWireBuffers() throws {
    let directory = try checkpoint()
    let allocatorCache: Int64 = 256
    let estimate = try ChatMemoryEstimate.estimateColQwen25(
      directory: directory,
      contextLimit: 48,
      maximumForwardTokens: 32,
      cacheLimitBytes: Int(allocatorCache),
      pageSize: 16)
    let textActivations: Int64 = 32 * (12 * 64 + 4 * 128) * 4
    let textScores: Int64 = 32 * 32 * 4 * 3 * 4
    let projection: Int64 = 32 * 8 * 4 * 4
    let imageActivations: Int64 = 16 * (12 * 32 + 4 * 64) * 4
    let imageScores: Int64 = 16 * 16 * 2 * 3 * 4
    let imageMasks: Int64 = 16 * 16 * 4 * 6
    let source: Int64 = 4_096 * 4_096 * 16 * 2
    let patches: Int64 = 16 * 16 * 16 * 2 * 3 * 4 * 2
    let merged: Int64 = 16 * 64 * 4
    let input = Int64(OpenAIEmbeddingRequest.maximumBodyBytes) * 4
    let output = Int64(MatrixBlob.maximumPayloadBytes) * 16
    let workspace =
      textActivations + textScores + projection + imageActivations + imageScores + imageMasks
      + source + patches + merged + input + output + allocatorCache
    expect(estimate.contextLength) == 32
    expect(estimate.parallel) == 1
    expect(estimate.modelBytes) == 48
    expect(estimate.allocatorPaddingBytes) == 16
    expect(estimate.cacheBytes) == 0
    expect(estimate.prefillBytes) == workspace
    expect(estimate.totalBytes) == workspace + 64
    expect(estimate.isLowerBound) == false
  }

  func testRouterRejectsWhenWeightsFitButTheEmbeddingWorkDoesNot() async throws {
    let directory = try checkpoint()
    let descriptor = ModelDescriptor(
      id: "colqwen",
      displayName: "ColQwen2.5",
      path: directory.path,
      sizeBytes: 48,
      kind: .embedding)
    let estimate = try ChatMemoryEstimate.estimateColQwen25(
      model: descriptor,
      contextLimit: 32,
      maximumForwardTokens: 32,
      cacheLimitBytes: 0)
    let expected = try XCTUnwrap(estimate)
    let reserve: Int64 = 128
    let router = ModelRouter(
      reserveBytes: reserve,
      memoryProbe: { MemoryReading(availableBytes: reserve + 48, underPressure: false) },
      embeddingEstimate: { model, _ in
        try ChatMemoryEstimate.estimateColQwen25(
          model: model, contextLimit: 32, maximumForwardTokens: 32, cacheLimitBytes: 0)
      },
      spawner: { model, _, _ in
        fail("The broker must reserve the embedding workspace before spawning.")
        throw ModelRouter.RouteError.backendLaunchFailed(modelID: model.id)
      },
      requestWaitTimeoutMillis: 0)
    do {
      _ = try await router.routeEmbeddingAndBegin(descriptor)
      fail("Expected the broker to reject the request.")
    } catch let error as ModelRouter.RouteError {
      guard case .insufficientHeadroom(_, let needed, _) = error else { throw error }
      expect(needed) == expected.totalBytes
    }
  }

  private func checkpoint() throws -> URL {
    let files = FileManager.default
    let directory = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try files.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try files.removeItem(at: directory) }
    let config = """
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
    let processor = """
      {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
       "min_pixels":1024,"max_pixels":4096,"merge_size":2,"patch_size":16,
       "temporal_patch_size":2,"image_processor_type":"Qwen2VLImageProcessor"}
      """
    try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
    try Data(processor.utf8).write(to: directory.appendingPathComponent("preprocessor_config.json"))
    let header = Data(
      """
      {"first":{"dtype":"F32","shape":[5],"data_offsets":[0,20]},
       "second":{"dtype":"F32","shape":[7],"data_offsets":[20,48]}}
      """.utf8)
    let prefix = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
    try (prefix + header + Data(count: 48)).write(
      to: directory.appendingPathComponent("model.safetensors"))
    return directory
  }
}
