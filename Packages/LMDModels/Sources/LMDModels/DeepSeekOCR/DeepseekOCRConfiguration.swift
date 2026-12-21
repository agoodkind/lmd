//
//  DeepseekOCRConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon

// MARK: - DeepseekOCRConfiguration

public struct DeepseekOCRConfiguration: Decodable, Sendable {
  let text: DeepseekOCRTextConfiguration
  let sam: SAM
  let clip: CLIP
  let imageSize: Int
  let referenceWindow: Int?
  public let imageTokenId: Int
  public var maxPositionEmbeddings: Int { text.context }
  var side: Int { imageSize / OCRShape.stride }
  var slots: Int { side * (side + 1) + 1 }

  struct SAM: Decodable, Sendable {
    enum CodingKeys: String, CodingKey {
      case width
      case layers
      case heads
      case globalAttnIndexes = "global_attn_indexes"
      case downsampleChannels = "downsample_channels"
      case windowSize = "window_size"
      case patchSize = "patch_size"
      case promptEmbedDim = "prompt_embed_dim"
    }

    let width: Int
    let layers: Int
    let heads: Int
    let globalAttnIndexes: [Int]
    let downsampleChannels: [Int]
    let windowSize: Int?
    let patchSize: Int?
    let promptEmbedDim: Int?
    var window: Int { windowSize ?? OCRShape.samWindow }
    var neck: Int { promptEmbedDim ?? OCRShape.maximumNeck }
  }

  struct CLIP: Decodable, Sendable {
    enum CodingKeys: String, CodingKey {
      case width
      case layers
      case heads
      case imageSize = "image_size"
      case patchSize = "patch_size"
    }

    let width: Int
    let layers: Int
    let heads: Int
    let imageSize: Int
    let patchSize: Int
  }

  private struct Vision: Decodable {
    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case modelName = "model_name"
      case imageSize = "image_size"
      case width
    }

    let modelType: String
    let modelName: String
    let imageSize: Int
    let width: Width
  }

  private struct Projector: Decodable {
    enum CodingKeys: String, CodingKey {
      case projectorType = "projector_type"
      case inputDim = "input_dim"
      case nEmbed = "n_embed"
    }

    let projectorType: String
    let inputDim: Int
    let nEmbed: Int
  }

  private struct Width: Decodable {

    let sam: SAM
    let clip: CLIP

    enum CodingKeys: String, CodingKey {
      case sam = "sam_vit_b"
      case clip = "clip-l-14-224"
    }
  }

  private struct Metadata: Decodable {
    enum CodingKeys: String, CodingKey {
      case architectures
      case modelType = "model_type"
      case tileTag = "tile_tag"
      case globalViewPos = "global_view_pos"
      case candidateResolutions = "candidate_resolutions"
      case visionConfig = "vision_config"
      case projectorConfig = "projector_config"
      case imageTokenIndex = "image_token_index"
      case imageTokenId = "image_token_id"
      case bosTokenId = "bos_token_id"
      case eosTokenId = "eos_token_id"
      case vocabSize = "vocab_size"
      case hiddenSize = "hidden_size"
      case quantization
      case quantizationConfig = "quantization_config"
    }

    let architectures: [String]
    let modelType: String
    let tileTag: String
    let globalViewPos: String
    let candidateResolutions: [[Int]]
    let visionConfig: Vision
    let projectorConfig: Projector
    let imageTokenIndex: Int?
    let imageTokenId: Int?
    let bosTokenId: Int
    let eosTokenId: Int
    let vocabSize: Int?
    let hiddenSize: Int?
    let quantization: BaseConfiguration.Quantization?
    let quantizationConfig: BaseConfiguration.Quantization?
  }

  private enum Key: String, CodingKey { case language = "language_config" }

  public init(from decoder: Decoder) throws {
    try self.init(from: decoder, unlimited: false)
  }

  init(from decoder: Decoder, unlimited: Bool) throws {
    let root = try Metadata(from: decoder)
    referenceWindow = try Self.window(root, decoder: decoder, unlimited: unlimited)
    let vision = root.visionConfig
    let projector = root.projectorConfig
    let fields = try decoder.container(keyedBy: Key.self)
    text = try DeepseekOCRTextConfiguration(
      from: fields.superDecoder(forKey: .language), referenceWindow: referenceWindow)
    imageSize = vision.imageSize
    sam = vision.width.sam
    clip = vision.width.clip
    imageTokenId = root.imageTokenIndex ?? root.imageTokenId ?? OCRShape.imageToken
    guard root.tileTag == "2D",
      root.globalViewPos == "head", vision.modelType == "vision",
      vision.modelName == "deeplip_b_l",
      root.bosTokenId == 0, root.eosTokenId == 1,
      root.vocabSize == nil || root.vocabSize == text.vocabulary,
      root.hiddenSize == nil || root.hiddenSize == text.width,
      root.imageTokenId == nil || root.imageTokenId == imageTokenId,
      (OCRShape.firstContentID..<text.vocabulary).contains(imageTokenId)
    else {
      throw ModelFactoryError.invalidConfiguration(
        unlimited
          ? "Check Unlimited-OCR model metadata." : "Check DeepSeek-OCR v1 model metadata.")
    }
    for settings in [root.quantization, root.quantizationConfig].compactMap(\.self) {
      guard settings.mode == .affine, settings.bits == OCRShape.affineBits,
        settings.groupSize == OCRShape.quantizationGroup
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Use 4-bit affine DeepSeek-OCR weights with groups of 64.")
      }
    }
    guard (OCRShape.stride...OCRShape.maximumPage).contains(imageSize),
      imageSize.isMultiple(of: OCRShape.stride),
      root.candidateResolutions == [[imageSize, imageSize]],
      (sam.patchSize ?? OCRShape.samPatchSize) == OCRShape.samPatchSize,
      (1...OCRShape.samDepth).contains(sam.layers),
      (1...OCRShape.maximumSAMWidth).contains(sam.width),
      (1...OCRShape.samHeads).contains(sam.heads),
      sam.width.isMultiple(of: sam.heads), (1...OCRShape.samWindow).contains(sam.window),
      (1...OCRShape.maximumNeck).contains(sam.neck),
      sam.globalAttnIndexes.allSatisfy({ (0..<sam.layers).contains($0) }),
      Set(sam.globalAttnIndexes).count == sam.globalAttnIndexes.count,
      sam.downsampleChannels.count == OCRShape.downsampleStages,
      (1...OCRShape.downsampleWidth).contains(sam.downsampleChannels[0]),
      sam.downsampleChannels[1] == clip.width, (1...OCRShape.clipWidth).contains(clip.width),
      (1...OCRShape.clipDepth).contains(clip.layers),
      (1...OCRShape.clipHeads).contains(clip.heads),
      clip.width.isMultiple(of: clip.heads),
      clip.patchSize == OCRShape.clipPatchSize, clip.imageSize == side * clip.patchSize,
      projector.projectorType == "linear", projector.inputDim == OCRShape.featureCount * clip.width,
      projector.nEmbed == text.width, slots + 1 < text.context
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check DeepSeek-OCR SAM, CLIP and projection dimensions.")
    }
  }

  private static func window(_ root: Metadata, decoder: Decoder, unlimited: Bool) throws -> Int? {
    if unlimited {
      guard root.modelType == "unlimited_ocr",
        root.architectures == ["UnlimitedOCRForCausalLM"],
        root.quantization == nil, root.quantizationConfig == nil,
        let window = try DeepseekOCRTextConfiguration.referenceWindow(in: decoder)
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Select a floating-point Unlimited-OCR checkpoint with its reference window.")
      }
      return window
    }
    try DeepseekOCRTextConfiguration.validateFullAttention(decoder)
    guard ["deepseekocr", "deepseek_vl_v2"].contains(root.modelType),
      root.architectures == ["DeepseekOCRForCausalLM"]
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check DeepSeek-OCR v1 model metadata.")
    }
    return nil
  }

  public func validate(processor: DeepseekOCRProcessorConfiguration) throws {
    guard processor.size == imageSize else {
      throw ModelFactoryError.invalidConfiguration(
        "The DeepSeek-OCR processor resolution differs from the model.")
    }
  }
}

// MARK: - DeepseekOCRProcessorConfiguration

public struct DeepseekOCRProcessorConfiguration: Decodable, Sendable {
  let size: Int
  let padToken: String?
  var slots: Int { (size / OCRShape.stride) * (size / OCRShape.stride + 1) + 1 }

  public init(from decoder: Decoder) throws {
    try self.init(from: decoder, unlimited: false)
  }

  init(from decoder: Decoder, unlimited: Bool) throws {
    struct Fields: Decodable {
      enum CodingKeys: String, CodingKey {
        case candidateResolutions = "candidate_resolutions"
        case patchSize = "patch_size"
        case downsampleRatio = "downsample_ratio"
        case imageToken = "image_token"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case normalize
        case processorClass = "processor_class"
        case padToken = "pad_token"
        case sftFormat = "sft_format"
        case addSpecialToken = "add_special_token"
        case maskPrompt = "mask_prompt"
      }

      let candidateResolutions: [[Int]]
      let patchSize: Int
      let downsampleRatio: Int
      let imageToken: String
      let imageMean: [Double]
      let imageStd: [Double]
      let normalize: Bool
      let processorClass: String?
      let padToken: String?
      let sftFormat: String?
      let addSpecialToken: CheckpointFlag?
      let maskPrompt: CheckpointFlag?
    }
    let fields = try Fields(from: decoder)
    if unlimited {
      guard fields.processorClass == "UnlimitedOcrProcessor",
        fields.sftFormat == "unlimitedocr", fields.addSpecialToken?.value == false,
        fields.maskPrompt?.value == false, let pad = fields.padToken, !pad.isEmpty
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Use the released Unlimited-OCR processor metadata.")
      }
    } else {
      guard
        fields.processorClass == nil || fields.processorClass == "DeepseekVLV2Processor"
          || fields.processorClass == "DeepseekOCRProcessor"
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the DeepSeek-OCR v1 processor configuration.")
      }
    }
    guard let page = fields.candidateResolutions.first?.first,
      (OCRShape.stride...OCRShape.maximumPage).contains(page),
      fields.candidateResolutions == [[page, page]], page.isMultiple(of: OCRShape.stride),
      fields.patchSize == OCRShape.samPatchSize, fields.downsampleRatio == OCRShape.downsampleRatio,
      fields.imageToken == "<image>",
      fields.imageMean == [OCRShape.midpoint, OCRShape.midpoint, OCRShape.midpoint],
      fields.imageStd == fields.imageMean, fields.normalize
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the DeepSeek-OCR v1 processor configuration.")
    }
    size = page
    padToken = unlimited ? fields.padToken : nil
  }
}
