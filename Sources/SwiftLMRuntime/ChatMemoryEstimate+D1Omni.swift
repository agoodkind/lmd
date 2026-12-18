//
//  ChatMemoryEstimate+D1Omni.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXVLM

private let log = AppLogger.logger(category: "D1OmniMemory")

extension ChatMemoryEstimate {
  struct D1OmniTextMetadata: Decodable {
    static let defaultWidth: Int64 = 1_024
    static let defaultHeads: Int64 = 16
    static let decisionHeadWidth: Int64 = 64

    let hiddenSize: Int64?
    let intermediateSize: Int64?
    let hiddenLayers: Int64?
    let heads: Int64?
    let kvHeads: Int64?
    let layers: [String]?
    let convLength: Int?
    let multiple: Int64?
    let feedForwardMultiplier: Double?

    enum CodingKeys: String, CodingKey {
      case hiddenSize = "hidden_size"
      case intermediateSize = "intermediate_size"
      case hiddenLayers = "num_hidden_layers"
      case heads = "num_attention_heads"
      case kvHeads = "num_key_value_heads"
      case layers = "layer_types"
      case convLength = "conv_L_cache"
      case multiple = "block_multiple_of"
      case feedForwardMultiplier = "block_ffn_dim_multiplier"
    }
  }

  struct D1OmniMetadata: Decodable {
    static let defaultContext = 16_384
    static let minimumText: Int64 = 64
    static let defaultImageText: Int64 = 896
    static let defaultAudioText: Int64 = 15_360
    let text: D1OmniTextMetadata?
    let vision: LFM2VLConfiguration.VisionConfiguration
    let audio: D1OmniAudioBudget?
    let projectorWidth: Int64?
    let maxLength: Int?
    let headLayers: Int64?
    let imageTextLength: Int64?
    let audioTextLength: Int64?

    var maximum: Int { maxLength ?? Self.defaultContext }
    var imageText: Int64 { imageTextLength ?? Self.defaultImageText }
    var audioText: Int64 { audioTextLength ?? Self.defaultAudioText }

    enum CodingKeys: String, CodingKey {
      case text = "text_config"
      case vision = "vision_config"
      case audio = "audio_config"
      case projectorWidth = "projector_hidden_size"
      case maxLength = "max_length"
      case headLayers = "head_layers"
      case imageTextLength = "image_text_length"
      case audioTextLength = "audio_text_length"
    }
  }

  struct D1OmniTextBudget {
    let hidden: Int64
    let heads: Int64
    let kvHeads: Int64
    let layers: Int64
    let attentionLayers: Int64
    let headLayers: Int64
    let intermediate: Int64
    let headWidth: Int64

    init(_ model: D1OmniMetadata, multiplier: Double) throws {
      let settings = model.text
      let defaultKVHeads: Int64 = 8
      let defaultLayers: Int64 = 16
      let defaultHeadLayers: Int64 = 2
      let tapCount = 3
      let defaultIntermediate: Int64 = 6_656
      let defaultMultiple: Int64 = 256
      hidden = settings?.hiddenSize ?? D1OmniTextMetadata.defaultWidth
      heads = settings?.heads ?? D1OmniTextMetadata.defaultHeads
      kvHeads = settings?.kvHeads ?? defaultKVHeads
      layers = settings?.hiddenLayers ?? defaultLayers
      headLayers = model.headLayers ?? defaultHeadLayers
      let decisionWidth = D1OmniTextMetadata.decisionHeadWidth
      guard hidden > 0, heads > 0, kvHeads > 0, layers > 0, headLayers >= 0,
        hidden.isMultiple(of: decisionWidth), hidden.isMultiple(of: heads),
        heads.isMultiple(of: kvHeads), (hidden / heads).isMultiple(of: Limits.pair)
      else {
        throw EstimationError.invalid("Check the D1 Omni trunk and decision head dimensions.")
      }
      headWidth = hidden / heads
      if let schedule = settings?.layers {
        guard schedule.count == layers,
          schedule.allSatisfy({ $0 == "conv" || $0 == "full_attention" })
        else { throw EstimationError.invalid("Check the D1 Omni layer schedule.") }
        attentionLayers = Int64(schedule.count { $0 == "full_attention" })
      } else {
        attentionLayers = 0
      }
      if attentionLayers < layers, (settings?.convLength ?? tapCount) != tapCount {
        throw EstimationError.invalid("Use the three-tap D1 Omni convolution.")
      }
      let width = settings?.intermediateSize ?? defaultIntermediate
      let multiple = settings?.multiple ?? defaultMultiple
      let reduced = try product(width, Limits.pair) / D1Budget.projections
      guard width > 0, multiple > 0, multiplier.isFinite, multiplier > 0,
        let scaled = Int64(exactly: (Double(reduced) * multiplier).rounded(.down)),
        scaled > 0
      else { throw EstimationError.invalid("Check the D1 Omni feed-forward width.") }
      intermediate = try product(sum(scaled, multiple - 1) / multiple, multiple)
    }

    func retainedPrefix(_ prefix: Int64) throws -> Int64 {
      let keysAndValues = try product(
        attentionLayers, Limits.pair, prefix, kvHeads, headWidth, Limits.floatBytes)
      let convolutionTaps = try product(layers - attentionLayers, hidden, Limits.floatBytes)
      return try sum(keysAndValues, convolutionTaps)
    }

    func workspace(
      _ budget: D1Budget,
      positions: Int64,
      textPositions: Int64,
      allowMedia: Bool
    ) throws -> Int64 {
      let scalar = Limits.floatBytes
      let convolutionBuffers: Int64 = 12
      let inputCopies: Int64 = 5
      let rotaryBuffers: Int64 = 5
      let headExpansion: Int64 = 4
      let maskBuffers: Int64 = 3
      let scorerBuffers: Int64 = 4
      // A batch cannot exceed the prefill budget, except when it contains one long question.
      // Prefix keys copied per row count toward the same padded-position bound.
      let attention = try budget.layerWork(
        hidden: hidden, intermediate: intermediate, queries: hidden, rows: positions)
      // Convolution layers keep their gates, taps and feed-forward states until eval.
      let convolutionWidth = try sum(
        product(convolutionBuffers, hidden), product(D1Budget.projections, intermediate))
      let convolution = try product(positions, convolutionWidth, scalar)
      let packing = try product(positions, hidden, inputCopies, scalar)
      let rotary = try product(positions, headWidth, rotaryBuffers, scalar)
      let headIntermediate = try product(hidden, headExpansion)
      let headRows = min(positions, max(budget.step, textPositions))
      let headWork = try budget.layerWork(
        hidden: hidden, intermediate: headIntermediate, queries: hidden, rows: headRows)
      let trunkScores = try budget.attentionWork(
        heads: heads, dimension: headWidth, queries: positions, keys: positions)
      let decisionWidth = D1OmniTextMetadata.decisionHeadWidth
      let headScores = try budget.attentionWork(
        heads: hidden / decisionWidth,
        dimension: decisionWidth,
        queries: headRows,
        keys: min(headRows, textPositions)
      )
      // The prefix mask can materialize a square boolean tensor in the first or single-row pass.
      let mask = try product(maskBuffers, positions, allowMedia ? positions : 1)
      let markers = try product(
        min(D1Budget.questions, budget.step), D1Budget.choices, hidden, scorerBuffers, scalar)
      return try sum(
        packing,
        rotary,
        mask,
        markers,
        product(layers - attentionLayers, convolution),
        product(attentionLayers, sum(attention, trunkScores)),
        product(headLayers, sum(headWork, headScores)))
    }
  }
}

// MARK: - ChatMemoryEstimate.D1Budget

extension ChatMemoryEstimate.D1Budget {
  func omniCosts(_ model: ChatMemoryEstimate.D1OmniMetadata) throws -> Costs {
    let minimum = ChatMemoryEstimate.D1OmniMetadata.minimumText
    guard tokens >= minimum, tokens < Int32.max else {
      throw ChatMemoryEstimate.EstimationError.invalid("Set a valid D1 Omni per-question context.")
    }
    let multiplier = model.text?.feedForwardMultiplier ?? 1
    let text = try ChatMemoryEstimate.D1OmniTextBudget(model, multiplier: multiplier)
    let work = try text.workspace(self, positions: tokens, textPositions: tokens, allowMedia: false)
    let media = try ChatMemoryEstimate.D1OmniMediaBudget(model, width: text.hidden)
    let precision = ChatMemoryEstimate.Limits.floatBytes
    guard images else { return Costs(cache: 0, prefill: work, bytes: precision) }
    guard model.imageText >= minimum, model.audioText >= minimum else {
      throw ChatMemoryEstimate.EstimationError.invalid("Check the D1 Omni media prompt limits.")
    }
    let imagePositions = try min(
      tokens, ChatMemoryEstimate.sum(media.imagePrefixPositions, model.imageText))
    let audioPositions = try min(
      tokens, ChatMemoryEstimate.sum(media.audioPrefixPositions, model.audioText))
    let imageWork = try text.workspace(
      self, positions: imagePositions, textPositions: model.imageText, allowMedia: true)
    let audioWork = try text.workspace(
      self, positions: audioPositions, textPositions: model.audioText, allowMedia: true)
    let cache = try text.retainedPrefix(min(tokens - minimum, media.prefixPositions))
    // The audio prefix finishes before scoring. Image graphs can remain live into scoring.
    let prefill = try max(
      work,
      ChatMemoryEstimate.sum(imageWork, media.imageWorkspace(self)),
      audioWork,
      media.audioWorkspace())
    log.debug("decision.omni_estimated_workspace bytes=\(prefill, privacy: .public)")
    return Costs(cache: cache, prefill: prefill, bytes: precision)
  }
}
