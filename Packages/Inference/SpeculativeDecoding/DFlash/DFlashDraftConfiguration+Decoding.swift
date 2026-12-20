//
//  DFlashDraftConfiguration+Decoding.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashDraftConfigurationDecoding")

extension DFlashDraftConfiguration {
  mutating func decodeDraftSettings(
    from decoder: Decoder, container: KeyedDecodingContainer<CodingKeys>, flatBlock: Int?
  ) throws {
    let extended = try decoder.container(keyedBy: ExtendedCodingKeys.self)
    let nestedBlock = isQwen35DFlash2 ? dflashConfig?.blockSize : nil
    blockSize = nestedBlock ?? flatBlock ?? blockSize
    if isQwen35DFlash2 {
      try checkQwenSettings(
        decoder, container: container, extended: extended, nestedBlock: nestedBlock)
    }
    if isDFlash2 {
      guard let draft = dflashConfig, let rank = draft.selectorRank, rank > 0,
        let topK = draft.selectorTopK, topK > 0, topK <= vocabularySize,
        let group = draft.convGroupSize, group > 0, hiddenSize > 0,
        hiddenSize.isMultiple(of: group),
        let taps = draft.convKernelSize, taps > 0, taps <= blockSize, blockSize > 1,
        taps <= Int(Int32.max) / DFlashGroupedConv.sideCount / (hiddenSize / group),
        rank <= Int32.max,
        let mask = draft.maskTokenId, (0..<vocabularySize).contains(mask),
        let targets = draft.targetLayerIds, !targets.isEmpty,
        targets.allSatisfy({ $0 >= 0 && $0 < Int.max }), isCausal != nil,
        let slidingWindow, slidingWindow > 0,
        layerTypes.count == numHiddenLayers, layerTypes.allSatisfy({ $0 == "sliding_attention" })
      else {
        throw DecodingError.dataCorruptedError(
          forKey: .dflashConfig,
          in: container,
          debugDescription:
            "DFlash2 requires explicit sliding attention and valid convolution, target layer and selector dimensions."
        )
      }
    }

    // Preserve flat theta precedence when decoding. Qwen3.5 checks both values at load time.
    let flat = try container.decodeIfPresent(Float.self, forKey: .ropeTheta)
    if !isDFlash2 || isQwen35DFlash2 {
      useSlidingWindow = try extended.decodeIfPresent(Bool.self, forKey: .useSlidingWindow)
    }
    if !isDFlash2 || isQwen35DFlash2 || flat == nil {
      ropeParameters = try extended.decodeIfPresent(RopeParameters.self, forKey: .ropeParameters)
    }
    if let theta = flat ?? ropeParameters?.ropeTheta {
      ropeTheta = theta
    } else if isQwen35DFlash2 {
      throw DecodingError.dataCorruptedError(
        forKey: .ropeTheta,
        in: container,
        debugDescription: "The DFlash2 draft requires a rotary frequency.")
    }
  }

  private func checkQwenSettings(
    _ decoder: Decoder,
    container: KeyedDecodingContainer<CodingKeys>,
    extended: KeyedDecodingContainer<ExtendedCodingKeys>,
    nestedBlock: Int?
  ) throws {
    let flat = try DFlashConfig(from: decoder)
    guard let draft = dflashConfig, draft.agrees(with: flat) else {
      throw DecodingError.dataCorruptedError(
        forKey: .dflashConfig,
        in: container,
        debugDescription: "The top-level draft settings disagree with dflash_config.")
    }
    let required: [CodingKeys] = [
      .modelType, .hiddenSize, .vocabularySize, .numTargetLayers,
      .numHiddenLayers, .intermediateSize, .numAttentionHeads, .numKeyValueHeads,
      .headDim, .maxPositionEmbeddings,
    ]
    guard
      try required.allSatisfy({ try container.contains($0) && !container.decodeNil(forKey: $0) }),
      nestedBlock != nil,
      !extended.contains(.quantization), !extended.contains(.quantizationConfig),
      !extended.contains(.textConfig)
    else {
      throw DecodingError.dataCorruptedError(
        forKey: .dflashConfig,
        in: container,
        debugDescription:
          "Select a complete unquantized Qwen3.5 DFlash2 draft with a nested block size.")
    }
  }

  private enum ExtendedCodingKeys: String, CodingKey {
    case quantization
    case quantizationConfig = "quantization_config"
    case textConfig = "text_config"
    case ropeParameters = "rope_parameters"
    case useSlidingWindow = "use_sliding_window"
  }
}

// MARK: - DFlashDraftConfiguration.DFlashConfig

extension DFlashDraftConfiguration.DFlashConfig {
  func agrees(with flat: Self) -> Bool {
    func matches<Value: Equatable>(_ path: KeyPath<Self, Value?>) -> Bool {
      guard let value = flat[keyPath: path] else { return true }
      return self[keyPath: path] == value
    }
    return matches(\.blockSize) && matches(\.targetLayerIds) && matches(\.maskTokenId)
      && matches(\.maskSource) && matches(\.convKernelSize) && matches(\.convGroupSize)
      && matches(\.selectorRank) && matches(\.selectorTopK) && matches(\.selectorSoftcapMode)
      && matches(\.causalHead) && matches(\.outputMultiplier) && matches(\.finalLogitSoftcapping)
  }
}
