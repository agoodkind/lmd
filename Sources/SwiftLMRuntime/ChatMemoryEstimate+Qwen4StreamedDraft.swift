//
//  ChatMemoryEstimate+Qwen4StreamedDraft.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "Qwen4StreamedDraftMemory")

extension ChatMemoryEstimate {
  public static func validateQwen4ExpertDFlash2Target(_ model: ModelDescriptor) throws {
    guard !model.path.lowercased().hasSuffix(".gguf"), try Model.read(configuration(model)).isQwen4
    else { throw EstimationError.invalid("Use native Qwen4 MoE safetensors for streamed DFlash2.") }
  }

  public static func estimateQwen4ExpertDFlash2(
    model: ModelDescriptor, metadata: Data, config: ModelLoadConfig
  ) throws -> Self {
    let target = try Model.read(metadata)
    guard target.isQwen4, !model.path.lowercased().hasSuffix(".gguf") else {
      throw EstimationError.invalid("Use native Qwen4 MoE safetensors for streamed DFlash2.")
    }
    guard let options = config.chat, options.supportsQwen4ExpertDFlash2,
      let draftPath = options.draftModel, let draftBytes = config.draftBytes, draftBytes > 0,
      let length = config.contextLength ?? target.maxPositionEmbeddings, length > 0
    else {
      throw EstimationError.invalid("Set native Qwen4 cache options, a draft and a context size.")
    }
    let targetDirectory = URL(fileURLWithPath: model.path, isDirectory: true)
    let draftDirectory = URL(fileURLWithPath: draftPath, isDirectory: true)
    let draftMetadata = try Data(contentsOf: draftDirectory.appendingPathComponent("config.json"))
    let draft = try Model.read(draftMetadata, dflash: true)
    let draftOptions = try JSONDecoder().decode([String: JSONValue].self, from: draftMetadata)
    guard draftOptions["is_causal"] != .bool(false),
      let captures = draft.dflashConfig?.targetLayerIds,
      draft.hiddenSize == target.hiddenSize, draft.vocabSize == target.vocabSize,
      !captures.isEmpty, captures.allSatisfy({ $0 >= 0 && $0 < target.numHiddenLayers - 1 })
    else {
      throw EstimationError.invalid("Select a causal Qwen4 DFlash2 draft with valid captures.")
    }
    let experts = ExpertStorage(try Qwen4ExpertStreaming.inspect(directory: targetDirectory))
    let targetSizes = try safetensorSizes(in: targetDirectory)
    let residentSizes = targetSizes.filter { !$0.key.contains(".mlp.switch_mlp.") }.values
    let residentPayload = try residentSizes.reduce(0) { try sum($0, $1) }
    let routedPayload = try targetSizes.values.reduce(0) { try sum($0, $1) } - residentPayload
    guard routedPayload == experts.streamedBytes, experts.streamedBytes < model.sizeBytes else {
      throw EstimationError.invalid("Check the streamed expert tensor inventory.")
    }
    let draftSizes = try qwen4DraftTensorSizes(in: draftDirectory)
    let draftPayload = try draftSizes.reduce(0) { try sum($0, $1) }
    let padding = try allocatorPadding(
      Array(residentSizes) + draftSizes, pageSize: Int64(getpagesize()))
    let estimate = try estimateOrdinary(
      metadata: streamedFloat32Metadata(metadata),
      modelBytes: max(residentPayload, model.sizeBytes - experts.streamedBytes),
      contextLength: length,
      gguf: nil,
      options: options,
      draftBytes: max(draftPayload, draftBytes),
      draftMetadata: streamedFloat32Metadata(draftMetadata),
      allocatorPaddingBytes: padding)
    var result = try estimate.includingExperts(experts)
    try result.reserveCandidateTrees(draftOptions, block: draft.blockSize)
    log.debug("memory.streamed_dflash_estimated bytes=\(result.totalBytes, privacy: .public)")
    return result
  }

  private mutating func reserveCandidateTrees(_ draft: [String: JSONValue], block: Int64?) throws {
    guard case .object(let settings) = draft["dflash_config"],
      case .int(let top) = settings["selector_top_k"]
    else { return }
    let maximum: Int64 = 16
    guard let block, block > 1, top > 0 else {
      throw EstimationError.invalid("Check the candidate selector width and draft block size.")
    }
    let depth = min(maximum, block - 1)
    let width = min(maximum, Int64(top))
    // The anchor has one score row. Later positions score each possible predecessor.
    let scoreRows = try Self.sum(1, Self.product(depth - 1, width))
    let scores = try Self.product(scoreRows, width, Limits.floatBytes)
    let nodes = min(maximum, Limits.pair * depth)
    let paths = try Self.product(nodes, Int64(MemoryLayout<(Int, Int?)>.stride))
    let extra = try Self.product(Int64(parallel), Self.sum(scores, paths))
    let previous = max(prefillBytes, decodeBytes)
    decodeBytes = try Self.sum(decodeBytes, extra)
    totalBytes = try Self.sum(totalBytes - previous, max(prefillBytes, decodeBytes))
  }

  static func streamedFloat32Metadata(_ data: Data) throws -> Data {
    var metadata = try JSONDecoder().decode([String: JSONValue].self, from: data)
    if case .object(var text)? = metadata["text_config"] {
      text["dtype"] = .string("float32")
      metadata["text_config"] = .object(text)
    } else {
      metadata["dtype"] = .string("float32")
    }
    return try JSONEncoder().encode(metadata)
  }

  private static func qwen4DraftTensorSizes(in directory: URL) throws -> [Int64] {
    let files = ["weights.safetensors", "model.safetensors"].map { filename in
      directory.appendingPathComponent(filename)
    }
    guard let checkpoint = files.first(where: { FileManager.default.fileExists(atPath: $0.path) })
    else { throw EstimationError.invalid("Select a local Qwen4 DFlash2 safetensors draft.") }
    return Array(try safetensorSizes(files: [checkpoint]).values)
  }
}
