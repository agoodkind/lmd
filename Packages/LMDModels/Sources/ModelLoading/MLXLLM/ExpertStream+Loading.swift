//
//  ExpertStream+Loading.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDWeights
import MLX
import MLXLMCommon

public typealias Qwen4ExpertStreaming = LMDWeights.ExpertStream

extension Qwen4MoEModel: CheckedExpertModel {}

// MARK: - ExpertStream

extension ExpertStream {
  public struct MemoryEstimate: Sendable {
    public let reservation: Qwen4ExpertReservation
    public let residentSizes: [Int64]
    public let float32: Bool
  }

  public static func inspect(directory: URL) throws -> Qwen4ExpertReservation {
    let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    return try ExpertLayout(directory: directory, data: data).reservation
  }

  public static func inspectDeepSeekV4(directory: URL, metadata: Data) throws
    -> MemoryEstimate
  {
    let layout = try ExpertLayout(directory: directory, data: metadata)
    guard case .deepseek = layout.target, let storage = layout.storage else {
      throw Qwen4ExpertError.invalid("Select a converted DeepSeek V4 safetensors checkpoint.")
    }
    return MemoryEstimate(
      reservation: layout.reservation,
      residentSizes: storage.residentSizes,
      float32: storage.requiresFloat32
    )
  }

  public static func inspectQwen35MoE(directory: URL, metadata: Data) throws
    -> MemoryEstimate
  {
    let layout = try ExpertLayout(directory: directory, data: metadata)
    guard case .qwen35 = layout.target, let storage = layout.storage else {
      throw Qwen4ExpertError.invalid("Select a converted Qwen3.5 MoE safetensors checkpoint.")
    }
    return MemoryEstimate(
      reservation: layout.reservation,
      residentSizes: storage.residentSizes,
      float32: storage.requiresFloat32
    )
  }

  convenience init(layout: ExpertLayout) {
    if case .deepseek(let config) = layout.target {
      let precise = config.gateTemperature != nil
      self.init(
        plan: layout.plan,
        weighting: precise ? .float32 : .expertPrecision,
        activate: { gate, up in
          ExpertStream.limitedProduct(gate, up, limit: config.limit, precise: precise)
        },
        weightedSum: weightedExpertSum
      )
    } else {
      self.init(
        plan: layout.plan,
        weighting: .standard,
        activate: compiledSiluProduct,
        weightedSum: weightedExpertSum
      )
    }
  }

  convenience init(gguf: GGUFExpertLayout) {
    self.init(layout: gguf, activate: compiledSiluProduct, weightedSum: weightedExpertSum)
  }
}
