//
//  Qwen3OmniThinker.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

struct Qwen3OmniThinkerConfiguration: Decodable, Sendable {
  private enum Limits {
    static let channels = 3
    static let layerLimit = 256
    static let visionWidth = 8_192
    static let visionIntermediate = 32_768
    static let rotaryGroup = 4
    static let patchLimit = 32
    static let mergeLimit = 4
    static let temporalPatch = 2
    static let gridLimit = 4_096
    static let textWidth = 65_536
    static let headLimit = 512
    static let vocabularyLimit = 2_000_000
    static let expertLimit = 1_024
    static let rotaryAxes = 3
    static let pair = 2
  }

  let language: Qwen3VLMoEConfiguration
  let audio: Qwen3OmniAudioConfiguration
  let audioTokenID: Int
  let videoPositionsPerSecond: Float?

  func validateVision() throws {
    let vision = language.visionConfiguration
    let text = language.textConfiguration
    let positions = Int(Double(max(0, vision.numPositionEmbeddings)).squareRoot())
    let boundaries = [
      language.visionStartTokenId, language.visionEndTokenId,
      language.imageTokenId, language.videoTokenId, audioTokenID,
    ]
    guard vision.modelType == "qwen3_omni_moe_vision_encoder", vision.inChannels == Limits.channels,
      vision.hiddenAct == "gelu_pytorch_tanh", (1...Limits.layerLimit).contains(vision.depth),
      (1...Limits.visionWidth).contains(vision.hiddenSize),
      (1...Limits.visionIntermediate).contains(vision.intermediateSize),
      vision.outHiddenSize == text.hiddenSize, vision.numHeads > 0,
      vision.hiddenSize.isMultiple(of: vision.numHeads),
      (vision.hiddenSize / vision.numHeads).isMultiple(of: Limits.rotaryGroup),
      (1...Limits.patchLimit).contains(vision.patchSize),
      (1...Limits.mergeLimit).contains(vision.spatialMergeSize),
      vision.temporalPatchSize == Limits.temporalPatch, (1...Limits.gridLimit).contains(positions),
      positions * positions == vision.numPositionEmbeddings,
      vision.deepstackVisualIndexes == Array(Set(vision.deepstackVisualIndexes)).sorted(),
      vision.deepstackVisualIndexes.allSatisfy({ (0..<vision.depth).contains($0) }),
      vision.deepstackVisualIndexes.count <= text.numHiddenLayers,
      text.ropeScaling?.mropeInterleaved == true,
      let sections = text.ropeScaling?.mropeSection, sections.count == Limits.rotaryAxes,
      sections.allSatisfy({ (0...text.headDim / Limits.pair).contains($0) }),
      sections.reduce(0, +) == text.headDim / Limits.pair,
      Set(boundaries).count == boundaries.count,
      boundaries.allSatisfy({ (0..<text.vocabSize).contains($0) })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check Qwen3 Omni still-image dimensions, interleaved MRoPE and DeepStack."
      )
    }
  }

  private enum Root: String, CodingKey {
    case family = "model_type"
    case thinker = "thinker_config"
  }

  private enum Thinker: String, CodingKey {
    case audio = "audio_config"
    case audioTokenID = "audio_token_id"
    case videoPositionsPerSecond = "position_id_per_seconds"
  }

  init(from decoder: any Decoder) throws {
    let root = try decoder.container(keyedBy: Root.self)
    guard try root.decode(String.self, forKey: .family) == "qwen3_omni_moe" else {
      throw ModelFactoryError.invalidConfiguration("Use Qwen3 Omni Thinker checkpoint metadata.")
    }
    let thinkerDecoder = try root.superDecoder(forKey: .thinker)
    language = try Qwen3VLMoEConfiguration(from: thinkerDecoder)
    let thinker = try thinkerDecoder.container(keyedBy: Thinker.self)
    audio = try thinker.decode(Qwen3OmniAudioConfiguration.self, forKey: .audio)
    audioTokenID = try thinker.decode(Int.self, forKey: .audioTokenID)
    videoPositionsPerSecond = try thinker.decodeIfPresent(
      Float.self,
      forKey: .videoPositionsPerSecond
    )
    let text = language.textConfiguration
    let markers = [audioTokenID, language.imageTokenId, language.videoTokenId]
    guard language.modelType == "qwen3_omni_moe_thinker",
      text.modelType == "qwen3_omni_moe_text_encoder",
      (1...Limits.layerLimit).contains(text.numHiddenLayers),
      (1...Limits.textWidth).contains(text.hiddenSize),
      (1...Limits.textWidth).contains(text.intermediateSize),
      (1...Limits.layerLimit).contains(text.numAttentionHeads), text.numKeyValueHeads > 0,
      text.numAttentionHeads.isMultiple(of: text.numKeyValueHeads),
      (Limits.pair...Limits.headLimit).contains(text.headDim),
      text.headDim.isMultiple(of: Limits.pair),
      text.ropeTheta.isFinite, text.ropeTheta > 0,
      text.rmsNormEps.isFinite, text.rmsNormEps > 0, text.maxPositionEmbeddings > 0,
      (1...Limits.vocabularyLimit).contains(text.vocabSize), Set(markers).count == markers.count,
      markers.allSatisfy({ (0..<text.vocabSize).contains($0) }),
      text.decoderSparseStep > 0, (0...Limits.expertLimit).contains(text.numExperts),
      text.numExperts == 0
        || ((1...text.numExperts).contains(text.numExpertsPerTok)
          && (1...Limits.textWidth).contains(text.moeIntermediateSize)),
      !text.attentionBias, text.hiddenAct == "silu", audio.outputDim == text.hiddenSize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Qwen3 Omni Thinker text and audio dimensions."
      )
    }
  }
}

// MARK: - Qwen3OmniThinker

/// The Thinker combines audio and image features with text tokens before decoding.
final class Qwen3OmniThinker: Module, VLMModel, KVCacheDimensionProvider {
  struct AudioInput {
    let features: MLXArray
    let clipLengths: [Int]
  }

  let configuration: Qwen3OmniThinkerConfiguration
  let frameVideo: Bool
  @ModuleInfo(key: "language_model") var language: Qwen3VLMoELanguage.LanguageModel
  @ModuleInfo(key: "audio_tower") var audio: Qwen3OmniAudioEncoder
  @ModuleInfo(key: "vision_tower") var vision: Qwen3VLVision.VisionModel

  init(
    _ configuration: Qwen3OmniThinkerConfiguration,
    frameVideo: Bool
  ) throws {
    self.configuration = configuration
    self.frameVideo = frameVideo
    _language.wrappedValue = Qwen3VLMoELanguage.LanguageModel(configuration.language)
    _audio.wrappedValue = try Qwen3OmniAudioEncoder(configuration.audio)
    try configuration.validateVision()
    _vision.wrappedValue = Qwen3VLVision.VisionModel(configuration.language.visionConfiguration)
  }

  var excludedCheckpointNamespaces: [String] {
    ["talker", "code2wav", "token2wav"]
  }

  func prepareCheckpoint(_ checkpoint: ModelCheckpoint) throws -> ModelCheckpoint {
    var result = try checkpoint.mapNames { key in
      if excludedCheckpointNamespaces.contains(where: { key == $0 || key.hasPrefix($0 + ".") }) {
        return nil
      }
      let prefix = "thinker."
      let name = key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : key
      if name.hasPrefix("visual.") || name.hasPrefix("vision_tower.") {
        guard !name.hasSuffix("position_ids") else { return nil }
        return Self.canonicalVisionName(name)
      }
      if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
        return "language_model." + name
      }
      return name
    }
    let text = configuration.language.textConfiguration
    if text.tieWordEmbeddings {
      result = try result.mapNames { $0.hasPrefix("language_model.lm_head.") ? nil : $0 }
    }
    try normalizeAudio(&result)
    try normalizeVision(vision, checkpoint: &result)
    guard text.numExperts > 0 else { return result }
    for layer in 0..<text.numHiddenLayers
    where !text.mlpOnlyLayers.contains(layer) && (layer + 1).isMultiple(of: text.decoderSparseStep)
    {
      try Self.stackExperts(
        layer: layer,
        count: text.numExperts,
        checkpoint: &result
      )
    }
    return result
  }

  private func normalizeAudio(_ result: inout ModelCheckpoint) throws {
    let heightAxis = 2
    let widthAxis = 3
    let audioLayout = [0, heightAxis, widthAxis, 1]
    let audioParameters = Dictionary(uniqueKeysWithValues: audio.parameters().flattened())
    for layer in ["conv2d1", "conv2d2", "conv2d3"] {
      let name = layer + ".weight"
      let key = "audio_tower." + name
      guard let expected = audioParameters[name], let tensor = result.weights[key],
        tensor.ndim == audioLayout.count, tensor.dtype.isFloatingPoint
      else {
        throw ModelFactoryError.invalidConfiguration("Provide Qwen3 Omni audio tensor \(key).")
      }
      if tensor.shape == expected.shape { continue }
      let converted = tensor.transposed(axes: audioLayout)
      guard converted.shape == expected.shape else {
        throw ModelFactoryError.invalidConfiguration(
          "Check Qwen3 Omni audio tensor shape at \(key)."
        )
      }
      result.weights[key] = converted
    }
  }

  private static func canonicalVisionName(_ name: String) -> String {
    let output =
      name.hasPrefix("visual.")
      ? "vision_tower." + name.dropFirst("visual.".count) : name
    guard output.contains("merger") else { return output }
    return output.replacingOccurrences(of: ".merger_list.", with: ".deepstack_merger_list.")
      .replacingOccurrences(of: ".ln_q.", with: ".norm.")
      .replacingOccurrences(of: ".mlp.0.", with: ".linear_fc1.")
      .replacingOccurrences(of: ".mlp.2.", with: ".linear_fc2.")
  }

  private func normalizeVision(
    _ vision: Qwen3VLVision.VisionModel,
    checkpoint: inout ModelCheckpoint
  ) throws {
    let prefix = "vision_tower."
    let timeAxis = 2
    let heightAxis = 3
    let widthAxis = 4
    let visionLayout = [0, timeAxis, heightAxis, widthAxis, 1]
    let projection = prefix + "patch_embed.proj.weight"
    for (name, parameter) in vision.parameters().flattened() {
      let key = prefix + name
      guard var weight = checkpoint.weights[key], weight.dtype.isFloatingPoint else {
        throw ModelFactoryError.invalidConfiguration("Provide Qwen3 Omni vision tensor \(key).")
      }
      if key == projection, weight.shape != parameter.shape, weight.ndim == visionLayout.count {
        weight = weight.transposed(axes: visionLayout)
      }
      guard weight.shape == parameter.shape else {
        throw ModelFactoryError.invalidConfiguration(
          "Check Qwen3 Omni vision tensor shape at \(key)."
        )
      }
      checkpoint.weights[key] = weight
    }
  }

  private static func stackExperts(
    layer: Int,
    count: Int,
    checkpoint: inout ModelCheckpoint
  ) throws {
    let root = "language_model.model.layers.\(layer).mlp."
    for projection in ["gate_proj", "down_proj", "up_proj"] {
      let combined = root + "switch_mlp." + projection
      for suffix in ["weight", "scales", "biases"] {
        let paths = (0..<count).map { index in
          root + "experts.\(index)." + projection + "." + suffix
        }
        guard paths.contains(where: { checkpoint.weights[$0] != nil }) else { continue }
        let destination = combined + "." + suffix
        guard checkpoint.weights[destination] == nil else {
          throw ModelFactoryError.invalidConfiguration(
            "Provide one Qwen3 Omni expert layout for \(destination)."
          )
        }
        let inputs = try paths.map { path in
          let modulePath = String(path.dropLast(suffix.count + 1))
          guard let tensor = checkpoint.weights.removeValue(forKey: path),
            checkpoint.perLayerQuantization?.quantization(layer: modulePath)
              == checkpoint.perLayerQuantization?.quantization(layer: combined)
          else { throw ModelFactoryError.invalidConfiguration("Check Qwen3 Omni expert \(path).") }
          return tensor
        }
        guard let first = inputs.first,
          inputs.allSatisfy({ $0.shape == first.shape && $0.dtype == first.dtype })
        else {
          throw ModelFactoryError.invalidConfiguration("Match expert shapes for \(destination).")
        }
        checkpoint.weights[destination] = stacked(inputs)
      }
    }
  }

  func audioEmbeddings(
    _ inputIDs: MLXArray,
    melAudio: [AudioInput?],
    allowedVisionMarker: Int? = nil
  ) throws -> MLXArray {
    let matrixRank = 2
    guard inputIDs.ndim == matrixRank, inputIDs.dtype.isInteger, inputIDs.dim(0) > 0,
      (1...configuration.language.textConfiguration.maxPositionEmbeddings).contains(
        inputIDs.dim(1)
      ),
      melAudio.count == inputIDs.dim(0)
    else { throw VLMError.processing("Match Qwen3 Omni audio to unpadded text prompts.") }
    let vocabulary = configuration.language.textConfiguration.vocabSize
    let metadata = configuration.language
    let unsupported = [metadata.imageTokenId, metadata.videoTokenId].filter { token in
      token != allowedVisionMarker
    }
    guard
      inputIDs.asArray(Int.self).allSatisfy({ token in
        (0..<vocabulary).contains(token) && !unsupported.contains(token)
      })
    else { throw VLMError.processing("Check the Qwen3 Omni Thinker media tokens.") }
    let features = try melAudio.map { clip in
      try Task.checkCancellation()
      return try clip.map { try audio($0.features, lengths: $0.clipLengths) }
    }
    let text = language.tokenEmbedding(inputIDs)
    return try Qwen3OmniAudioPlacement.insert(
      features,
      into: text,
      inputIDs: inputIDs,
      audioTokenID: configuration.audioTokenID
    )
  }
}
