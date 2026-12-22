//
//  GGUFModelInfo.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF
import LMDWeights
import MLXLMCommon

public typealias GGUFModelInfo = LMDWeights.GGUFModelInfo

// MARK: - GGUFModelInfo

extension GGUFModelInfo {
  public static func inspect(
    url: URL,
    includeVision: Bool = true,
    streamExperts: Bool = false,
    includePrediction: Bool = false
  ) throws -> Self {
    guard !streamExperts || !includeVision else {
      throw GGUFError("Select text-only inspection when streaming GGUF experts.")
    }
    let text = try GGUFCheckpoint(url: url, streamExperts: streamExperts)
    var info = text.info
    if includePrediction { try info.inspectPrediction(in: text) }
    let vision: GGUFVisionProjector?
    if includeVision,
      let projector = try GGUFVisionPair.projectorURL(for: url, architecture: info.architecture)
    {
      let checkpoint = try GGUFVisionCheckpoint(text: text, projectorURL: projector)
      info = checkpoint.info
      vision = checkpoint.projector
    } else {
      vision = nil
    }
    try info.finishInspection(archive: text.archive, projector: vision)
    return info
  }

  private mutating func inspectPrediction(in text: GGUFCheckpoint) throws {
    guard text.archive.streamExperts, architecture == "qwen35moe", mtpLayers == 1,
      case .qwen35(_, let config) = text.layout
    else {
      throw GGUFError("Select a streamed Qwen3.5 MoE target with an embedded prediction layer.")
    }
    // The drafter loads prediction tensors separately. Inspection needs only the buffer sizes.
    let layout = try config.layout(for: text.archive, includePrediction: true)
    try includePrediction(layout.buffers)
  }

  public static func loadMTPDrafter(from url: URL) throws -> MTPDrafterContainer {
    let archive = try GGUFArchive(url: url)
    guard case .text(let arch) = archive.metadata["general.architecture"],
      arch == "qwen35" || arch == "qwen35moe"
    else { throw GGUFError("Expected Qwen3.5 text weights.") }
    let checkpoint = try GGUFCheckpoint(archive: archive)
    guard checkpoint.info.mtpLayers == 1,
      case let .qwen35(layout, config) = checkpoint.layout
    else {
      throw GGUFError("Choose a Qwen3.5 GGUF with an embedded prediction layer.")
    }
    let drafter = Qwen35MTPDraftModel(config, preconvertedNorms: true)
    try layout.load(into: drafter, mtp: true)
    materializeModelForInference(drafter)
    return MTPDrafterContainer(
      context: .init(configuration: .init(directory: url), model: drafter)
    )
  }

  public static func withAdapterShapes(
    at url: URL,
    requiresQwen2: Bool,
    validate: ((Int, String) throws -> [Int]?) throws -> Void
  ) throws {
    let checkpoint = try GGUFCheckpoint(url: url)
    guard !requiresQwen2 || checkpoint.info.architecture == "qwen2" else {
      throw GGUFError("Use a GGUF LoRA file with a dense Qwen2 GGUF checkpoint.")
    }
    try validate { index, name in
      if checkpoint.info.architecture == "llama",
        name == "self_attn.q_proj" || name == "self_attn.k_proj"
      {
        throw GGUFError(
          "Llama GGUF uses a different rotary row order for query and key projections."
        )
      }
      return checkpoint.layout.adapterShape("model.layers.\(index).\(name)")
    }
  }
}
