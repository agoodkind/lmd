//
//  ChatMemoryEstimate+ColQwen25.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLMCommon
import MLXVLM
import SwiftLMCore
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ColQwen25Memory")

extension ChatMemoryEstimate {
  public static func estimateColQwen25(
    model: ModelDescriptor, contextLimit: Int, maximumForwardTokens: Int, cacheLimitBytes: Int
  ) throws -> Self? {
    guard try isColQwen25(model) else { return nil }
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    return try estimateColQwen25(
      directory: directory,
      contextLimit: contextLimit,
      maximumForwardTokens: maximumForwardTokens,
      cacheLimitBytes: cacheLimitBytes,
      pageSize: Int64(getpagesize()))
  }

  public static func isColQwen25(_ model: ModelDescriptor) throws -> Bool {
    guard model.kind == .embedding else { return false }
    let url = URL(fileURLWithPath: model.path, isDirectory: true).appendingPathComponent(
      "config.json")
    guard FileManager.default.fileExists(atPath: url.path) else { return false }
    let metadata = try Data(contentsOf: url)
    let decoder = JSONDecoder.json5()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(ColQwen25ModelType.self, from: metadata).modelType == "colqwen2_5"
  }

  private struct ColQwen25ModelType: Decodable {
    let modelType: String?
  }

  static func estimateColQwen25(
    directory: URL,
    contextLimit: Int,
    maximumForwardTokens: Int,
    cacheLimitBytes: Int,
    pageSize: Int64
  ) throws -> Self {
    let geometry = try ColQwen25Geometry(
      configuration: Data(contentsOf: directory.appending(component: "config.json")),
      preprocessor: Data(contentsOf: directory.appending(component: "preprocessor_config.json")))
    let checkpointSize = geometry.backbone.textConfiguration.maxPositionEmbeddings
    let context = min(checkpointSize, maximumForwardTokens, contextLimit)
    guard context > 0, cacheLimitBytes >= 0, pageSize > 0 else {
      throw EstimationError.invalid("Check the ColQwen2.5 context and allocator budget.")
    }
    let tensors = try safetensorSizes(in: directory) { name, dtype, shape, bytes in
      guard let shape, let dtype, !shape.isEmpty, shape.allSatisfy({ $0 >= 0 }) else {
        throw EstimationError.invalid("Check the ColQwen2.5 tensor header for \(name).")
      }
      let scalarBytes = try colQwen25StorageBytes(dtype)
      let elements = try shape.reduce(Int64(1)) { try product($0, Int64($1)) }
      guard bytes == (try product(elements, scalarBytes)) else {
        throw EstimationError.invalid("Check the ColQwen2.5 tensor byte count for \(name).")
      }
    }
    guard !tensors.isEmpty else {
      throw EstimationError.invalid("Provide ColQwen2.5 safetensors weights.")
    }
    let sizes = Array(tensors.values)
    let weights = try sizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(sizes, pageSize: pageSize)
    guard weights > 0 else { throw EstimationError.invalid("Check the ColQwen2.5 weight size.") }
    let budget = ColQwen25Budget(geometry: geometry, context: Int64(context))
    // Keep a second padded copy during checkpoint conversion and materialization.
    let loadWork = try sum(weights, padding)
    let forward = try budget.workspace()
    let workspace = try sum(max(loadWork, forward), Int64(cacheLimitBytes))
    let total = try sum(weights, padding, workspace)
    log.debug("embedding.colqwen25_reserved bytes=\(total, privacy: .public)")
    return Self(
      modelBytes: weights,
      allocatorPaddingBytes: padding,
      outputCastBytes: nil,
      layerCastBytes: nil,
      draftBytes: 0,
      cacheBytes: 0,
      draftCacheBytes: 0,
      promptSnapshotBytes: nil,
      historySnapshotBytes: nil,
      prefillBytes: workspace,
      decodeBytes: 0,
      totalBytes: total,
      parallel: 1,
      contextLength: context,
      kvBits: 0,
      isLowerBound: false)
  }

  private static func colQwen25StorageBytes(_ dtype: String) throws -> Int64 {
    switch dtype {
    case "U8", "I8", "BOOL", "F8_E4M3", "F8_E8M0": 1
    case "F16", "BF16", "U16", "I16": Limits.pair
    case "F32", "U32", "I32": Limits.floatBytes
    default: throw EstimationError.invalid("Unsupported ColQwen2.5 weight type \(dtype).")
    }
  }

  struct ColQwen25Budget {
    let geometry: ColQwen25Geometry
    let context: Int64

    private static let hiddenCopies: Int64 = 12
    private static let mlpCopies: Int64 = 4
    private static let attentionCopies: Int64 = 3
    private static let visionMaskCopies: Int64 = 6
    private static let imageBytesPerPixel: Int64 = 16
    private static let imageDecodeCopies: Int64 = 2
    private static let requestCopies: Int64 = 4
    private static let matrixCopies: Int64 = 16
    private static let projectedRowCopies: Int64 = 4

    func workspace() throws -> Int64 {
      let text = geometry.backbone.textConfiguration
      let decode = try layer(
        rows: context,
        width: Int64(text.hiddenSize),
        intermediate: Int64(text.intermediateSize),
        heads: Int64(text.attentionHeads))
      let projection = try product(
        context, Int64(geometry.embeddingWidth), Self.projectedRowCopies, Limits.floatBytes)
      let request = try product(
        Int64(OpenAIEmbeddingRequest.maximumBodyBytes), Self.requestCopies)
      // This includes matrix rows, both XPC envelopes and decimal Float32 JSON copies.
      let wire = try product(Int64(MatrixBlob.maximumPayloadBytes), Self.matrixCopies)
      return try sum(decode, projection, imageWorkspace(), request, wire)
    }

    func imageWorkspace() throws -> Int64 {
      let vision = geometry.backbone.visionConfiguration
      let pixels = Int64(geometry.processor.maxPixels)
      let patchArea = try product(Int64(vision.patchSize), Int64(vision.patchSize))
      let rows = pixels / patchArea
      let tower = try layer(
        rows: rows,
        width: Int64(vision.hiddenSize),
        intermediate: Int64(vision.intermediateSize),
        heads: Int64(vision.numHeads))
      let masks = try product(rows, rows, Limits.floatBytes, Self.visionMaskCopies)
      let source = try product(
        Int64(ColQwen25InputPolicy.maximumSourcePixels),
        Self.imageBytesPerPixel,
        Self.imageDecodeCopies)
      let patches = try product(
        rows,
        patchArea,
        Int64(vision.temporalPatchSize),
        Int64(vision.inChannels),
        Limits.floatBytes,
        Limits.pair)
      let merged = try product(rows, Int64(vision.outHiddenSize), Limits.floatBytes)
      return try sum(tower, masks, source, patches, merged)
    }

    private func layer(rows: Int64, width: Int64, intermediate: Int64, heads: Int64) throws -> Int64
    {
      // Retrieval evaluates each layer before building the next layer's graph.
      // Reserve dense scores and softmax even when MLX uses a fused kernel.
      let widthCopies = try sum(
        product(width, Self.hiddenCopies), product(intermediate, Self.mlpCopies))
      let activations = try product(rows, widthCopies, Limits.floatBytes)
      let scores = try product(rows, rows, heads, Self.attentionCopies, Limits.floatBytes)
      return try sum(activations, scores)
    }
  }
}
