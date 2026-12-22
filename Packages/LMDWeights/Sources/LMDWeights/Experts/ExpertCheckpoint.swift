//
//  ExpertCheckpoint.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDGGUF

public struct ExpertCheckpoint {
  public enum Model {
    case qwen4
    case qwen35(excluding: [String])
    case miMo(validate: ([String: MiMoTensor]) throws -> Void)
    case deepSeek
  }

  public let plan: ExpertPlan
  public let storage: ExpertStorage?

  public init(
    directory: URL,
    files: [URL],
    model: Model,
    indices: [Int],
    hidden: Int,
    intermediate: Int,
    experts: Int,
    topK: Int,
    settings: (String) -> ExpertQuantization?
  ) throws {
    let block: String
    if case .deepSeek = model {
      block = "ffn"
    } else {
      block = "mlp"
    }

    var headers = [String: ExpertTensor.Header]()
    var tensors = try ExpertTensor.collect(
      directory: directory, files: files, experts: experts, namespace: ".\(block).switch_mlp."
    ) { name, header in
      if case .qwen4 = model { return }
      headers[name] = header
    }

    let prefix: String
    let restrictPacking: Bool
    switch model {
    case .qwen4:
      prefix = "model.layers"
      restrictPacking = false
      storage = nil
    case .qwen35(let excluded):
      prefix = "language_model.model.layers"
      restrictPacking = false
      // The prediction head loads its own experts.
      tensors = tensors.filter { name, _ in
        !excluded.contains { name.hasPrefix($0 + ".") }
      }
      storage = ExpertStorage(headers: headers) { tensors[$0] != nil }
    case .miMo(let validate):
      prefix = "model.layers"
      restrictPacking = true
      storage = try ExpertStorage.miMo(headers: headers, streamed: true, validate: validate)
    case .deepSeek:
      prefix = "model.layers"
      restrictPacking = true
      storage = try ExpertStorage.deepSeekV4(headers: headers)
    }
    plan = try ExpertPlan(
      layerPrefix: prefix,
      block: block,
      indices: indices,
      hidden: hidden,
      intermediate: intermediate,
      experts: experts,
      topK: topK,
      tensors: tensors,
      restrictPacking: restrictPacking,
      settings: settings)
  }
}
