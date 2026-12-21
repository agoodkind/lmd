//
//  ModelCatalog+Vision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLMCommon
import MLXVLM
import SwiftLMCore

private let log = AppLogger.logger(category: "VisionMetadata")

extension ModelCatalog {
  struct VisionMetadata {
    static let families = Inkling2ProcessorLoadingResolver.modelTypes.union([
      "qwen3_vl", "qwen3_5", "qwen3_5_moe", "qwen3_8", "prism_hadamard_qwen35", "qwen4_exp",
    ])
    let markers: [String: Int]
    let capabilities: ModelCapabilities

    private struct Text: Decodable {
      let modelType: String?
      let hiddenSize: Int
      let numAttentionHeads: Int
      let numHiddenLayers: Int
      let vocabSize: Int
    }

    private struct Vision: Decodable {
      let modelType: String?
      let textHiddenSize: Int?
      let nativePatchSize: Int?
      let adapterMergeSize: Int?
    }

    private struct Components: Decodable {
      let text: Bool
      let vision: Bool
    }

    private struct Metadata: Decodable {
      let architectures: [String]?
      let imageTokenId: Int?
      let videoTokenId: Int?
      let visionStartTokenId: Int?
      let visionEndTokenId: Int?
      let textConfig: Text
      let visionConfig: Vision
      let components: Components?
    }

    static func resolve(family: String, model: Data, directory: URL, processor: Data?) throws
      -> Self?
    {
      let metadata = JSONDecoder()
      metadata.keyDecodingStrategy = .convertFromSnakeCase
      let fields = try metadata.decode(Metadata.self, from: model)
      // Qwen35 derives the head width and expands the layer schedule during decoding.
      let text = fields.textConfig
      let maximumLayers = 1_024
      guard text.numAttentionHeads > 0, text.hiddenSize > 0, text.vocabSize > 0,
        (1...maximumLayers).contains(text.numHiddenLayers)
      else { return nil }
      let context = VLMProcessorLoadingContext(
        modelId: directory.path, modelType: family, configurationData: model)
      let decoder = JSONDecoder()
      decoder.allowsJSON5 = true
      log.debug("catalog.checking_vision family=\(family, privacy: .public)")
      if family == "qwen3_vl" {
        guard let processor else { return nil }
        return try qwen3VL(fields, model: model, processor: processor)
      }
      if Inkling2ProcessorLoadingResolver.modelTypes.contains(family) {
        return try inkling(fields, context: context, processor: processor, decoder: decoder)
      }
      return try qwen(fields, context: context, processor: processor, decoder: decoder)
    }

    private static func qwen3VL(_ fields: Metadata, model: Data, processor: Data) throws -> Self? {
      let decoder = JSONDecoder()
      let config = try decoder.decode(Qwen3VLConfiguration.self, from: model)
      let tower = config.visionConfiguration
      let text = config.textConfiguration
      let settings = try decoder.decode(Qwen3VLProcessorConfiguration.self, from: processor)
      let declared = try decoder.decode(BaseProcessorConfiguration.self, from: processor)
      guard declared.processorClass == "Qwen3VLProcessor", tower.patchSize > 0,
        tower.spatialMergeSize > 0, tower.temporalPatchSize > 0, tower.numHeads > 0,
        tower.hiddenSize > 0, tower.hiddenSize.isMultiple(of: tower.numHeads),
        tower.outHiddenSize == text.hiddenSize, text.numKeyValueHeads > 0,
        text.numAttentionHeads.isMultiple(of: text.numKeyValueHeads),
        fields.imageTokenId == config.imageTokenIndex,
        fields.videoTokenId == nil || fields.videoTokenId == config.videoTokenIndex,
        settings.patchSize == tower.patchSize, settings.mergeSize == tower.spatialMergeSize,
        settings.temporalPatchSize == tower.temporalPatchSize,
        settings.imageMean.count == tower.inChannels, settings.imageStd.count == tower.inChannels
      else { return nil }
      return qwenCapabilities(fields)
    }

    private static func settings(
      _ processor: Data?,
      context: VLMProcessorLoadingContext,
      resolver: any VLMProcessorLoadingResolver,
      decoder: JSONDecoder
    ) throws -> VLMProcessorConfiguration? {
      guard let processor else {
        return try resolver.fallbackProcessorConfiguration(for: context)
      }
      let declared = try decoder.decode(BaseProcessorConfiguration.self, from: processor)
      let resolved = try resolver.processorType(
        for: context, declaredProcessorType: declared.processorClass)
      guard resolved == nil || resolved == declared.processorClass else { return nil }
      return VLMProcessorConfiguration(data: processor, processorType: declared.processorClass)
    }

    private static func inkling(
      _ fields: Metadata,
      context: VLMProcessorLoadingContext,
      processor: Data?,
      decoder: JSONDecoder
    ) throws -> Self? {
      let loop = context.modelType == "inkling2_loop"
      let architecture =
        loop ? "Inkling2LoopForConditionalGeneration" : "Inkling2ForConditionalGeneration"
      let textType = loop ? "inkling2_loop_text" : "inkling2_text"
      let config = try decoder.decode(Inkling2Configuration.self, from: context.configurationData)
      let text = config.textConfiguration
      let metadata = fields.visionConfig
      if let schedule = text.loop {
        guard schedule.coreStart >= 0, schedule.coreEnd > schedule.coreStart,
          schedule.coreEnd <= text.hiddenLayers, schedule.passes > 0, schedule.gateRank > 0
        else { return nil }
      }
      guard fields.architectures == [architecture], (text.loop != nil) == loop,
        fields.textConfig.modelType == nil || fields.textConfig.modelType == textType,
        metadata.modelType == nil || metadata.modelType == "inkling2_vision",
        metadata.textHiddenSize == nil || metadata.textHiddenSize == text.hiddenSize,
        let vision = config.visionConfiguration,
        metadata.nativePatchSize == vision.patchSize, metadata.adapterMergeSize == vision.mergeSize,
        vision.patchSize > 0, vision.mergeSize > 0, vision.positionGridSize > 0,
        vision.hiddenLayers > 0, vision.hiddenSize > 0, vision.attentionHeads > 0,
        vision.hiddenSize.isMultiple(of: vision.attentionHeads), vision.projectionHiddenSize > 0,
        config.imageTokenId >= 0, config.imageTokenId < text.unpaddedVocabularySize,
        text.unpaddedVocabularySize <= text.vocabularySize
      else { return nil }
      guard
        let selected = try settings(
          processor,
          context: context,
          resolver: Inkling2ProcessorLoadingResolver(),
          decoder: decoder),
        selected.processorType == "Inkling2Processor"
      else { return nil }
      let image = try decoder.decode(Inkling2ProcessorConfiguration.self, from: selected.data)
      guard image.patchSize == vision.patchSize, image.mergeSize == vision.mergeSize,
        image.imageTokenId == config.imageTokenId
      else { return nil }
      return Self(
        markers: ["<|unused_\(config.imageTokenId)|>": config.imageTokenId],
        capabilities: ModelCapabilities(text: true, vision: true, video: false))
    }

    private static func qwen(
      _ fields: Metadata,
      context: VLMProcessorLoadingContext,
      processor: Data?,
      decoder: JSONDecoder
    ) throws -> Self? {
      if context.modelType == "qwen4_exp" {
        guard let processor, fields.videoTokenId != nil else { return nil }
        try Qwen4MoE.validateFlashNext(
          configuration: context.configurationData, processor: processor)
        return qwenCapabilities(fields)
      }
      var processors = ["Qwen3VLProcessor", "Qwen3_5VLProcessor", "Qwen3_5_VLProcessor"]
      if context.modelType == "qwen3_8" {
        processors += ["Qwen3_8VLProcessor", "Qwen3_8_VLProcessor"]
      }
      let config = try decoder.decode(Qwen35Configuration.self, from: context.configurationData)
      guard !config.isHeadless, try validQwenFamily(fields, config: config, context: context),
        fields.imageTokenId == config.imageTokenIndex,
        fields.videoTokenId == nil || fields.videoTokenId == config.videoTokenIndex,
        validTower(config.visionConfiguration, width: config.textConfiguration.hiddenSize),
        let selected = try settings(
          processor, context: context, resolver: Qwen35ProcessorLoadingResolver(), decoder: decoder),
        processors.contains(selected.processorType)
      else { return nil }
      let imageSettings = try decoder.decode(
        Qwen3VLProcessorConfiguration.self, from: selected.data)
      guard compatible(imageSettings, with: config.visionConfiguration) else { return nil }
      return qwenCapabilities(fields)
    }

    private static func qwenCapabilities(_ fields: Metadata) -> Self? {
      guard let start = fields.visionStartTokenId, let end = fields.visionEndTokenId,
        let image = fields.imageTokenId
      else { return nil }
      var tokenIDs = ["<|vision_start|>": start, "<|vision_end|>": end, "<|image_pad|>": image]
      if let videoID = fields.videoTokenId {
        tokenIDs["<|video_pad|>"] = videoID
      }
      let vocabulary = fields.textConfig.vocabSize
      guard Set(tokenIDs.values).count == tokenIDs.count,
        tokenIDs.values.allSatisfy({ (0..<vocabulary).contains($0) })
      else { return nil }
      let video = fields.videoTokenId != nil
      return Self(
        markers: tokenIDs,
        capabilities: ModelCapabilities(
          text: true,
          vision: true,
          video: video,
          videoSamplingFPS: video ? ModelCatalog.qwenFamilySamplingFPS() : nil))
    }

    private static func validQwenFamily(
      _ fields: Metadata, config: Qwen35Configuration, context: VLMProcessorLoadingContext
    ) throws -> Bool {
      let text = config.textConfiguration
      let tower = config.visionConfiguration.modelType
      guard text.kvHeads > 0, text.attentionHeads.isMultiple(of: text.kvHeads),
        text.linearNumKeyHeads > 0, text.linearNumValueHeads > 0,
        text.linearNumValueHeads.isMultiple(of: text.linearNumKeyHeads)
      else { return false }
      if context.modelType == "qwen3_5_moe" {
        return fields.architectures == ["Qwen3_5MoeForConditionalGeneration"]
          && text.modelType == "qwen3_5_moe_text"
          && ["qwen3_5_moe", "qwen3_5_moe_vision"].contains(tower)
          && text.numExpertsPerTok > 0 && text.numExpertsPerTok <= text.numExperts
          && text.moeIntermediateSize > 0 && text.sharedExpertIntermediateSize > 0
      }
      if context.modelType == "qwen3_8", text.modelType == "qwen3_8_text" {
        return fields.architectures == ["Qwen3_8ForConditionalGeneration"]
          && text.numExperts == 0 && ["qwen3_8", "qwen3_8_vision"].contains(tower)
      }
      guard text.modelType == "qwen3_5_text", text.numExperts == 0,
        ["qwen3_5", "qwen3_5_vision"].contains(tower)
      else { return false }
      if context.modelType == "qwen3_5" || context.modelType == "qwen3_8" {
        return fields.architectures == ["Qwen3_5ForConditionalGeneration"]
      }
      guard fields.components?.text == true, fields.components?.vision == true else { return false }
      let manifest = try JSONDecoder().decode(
        HadamardQuantizedManifest.self, from: context.configurationData)
      _ = try HadamardQuantizedCheckpointPolicy(
        manifest: manifest,
        baseModelType: "qwen3_5",
        tensorNamespace: "mlx-vlm-qwen3_5",
        pathPrefix: "language_model.")
      let ternaryBits = 2
      let group = 128
      return manifest.quantization.bits == ternaryBits && manifest.quantization.groupSize == group
        && manifest.quantization.mode == .affine
        && manifest.modules.allSatisfy { entry in
          guard SignedBlockHadamard.isValidBlockSize(entry.block) else { return false }
          if entry.embedding || entry.path == "model.embed_tokens" {
            return entry.embedding && entry.path == "model.embed_tokens"
              && text.hiddenSize.isMultiple(of: entry.block)
          }
          if entry.path == "lm_head" {
            return !text.tieWordEmbeddings && text.hiddenSize.isMultiple(of: entry.block)
          }
          return entry.path.hasPrefix("model.layers.")
        }
    }

    private static func validTower(
      _ vision: Qwen35Configuration.VisionConfiguration, width: Int
    ) -> Bool {
      let channels = 3
      let headMultiple = 4
      guard vision.depth > 0, vision.hiddenSize > 0, vision.intermediateSize > 0,
        vision.inChannels == channels, vision.outHiddenSize == width, vision.numHeads > 0,
        vision.hiddenSize.isMultiple(of: vision.numHeads),
        (vision.hiddenSize / vision.numHeads).isMultiple(of: headMultiple),
        vision.patchSize > 0, vision.temporalPatchSize > 0, vision.spatialMergeSize > 0,
        vision.numPositionEmbeddings > 0, vision.deepstackVisualIndexes.isEmpty
      else { return false }
      let side = Int(Double(vision.numPositionEmbeddings).squareRoot())
      return side * side == vision.numPositionEmbeddings
    }

    private static func compatible(
      _ processor: Qwen3VLProcessorConfiguration,
      with vision: Qwen35Configuration.VisionConfiguration
    ) -> Bool {
      ["Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"].contains(processor.imageProcessorType)
        && processor.patchSize == vision.patchSize && processor.mergeSize == vision.spatialMergeSize
        && processor.temporalPatchSize == vision.temporalPatchSize
        && processor.imageMean.count == vision.inChannels
        && processor.imageMean.allSatisfy(\.isFinite)
        && processor.imageStd.count == vision.inChannels
        && processor.imageStd.allSatisfy { $0.isFinite && $0 > 0 }
        && processor.minPixels > 0 && processor.maxPixels >= processor.minPixels
    }
  }
}
