//
//  UnlimitedOCRBase.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon

// MARK: - UnlimitedOCRBase

/// Loads one page from an Unlimited-OCR checkpoint.
public enum UnlimitedOCRBase {
  public static let cropContextKey = "unlimitedOCRCropToPatches"
  public static let maximumRequestBytes =
    OCRShape.requestMiB * OCRShape.kibibyte * OCRShape.kibibyte
  public static let maximumPromptBytes = OCRShape.bytesPerScalar * OCRShape.promptLength
  public static let maximumSourcePixels = 16_777_216

  public struct CropLayout: Sendable {
    public let tileSize: Int
    public let maximumTiles: Int
  }

  public struct Geometry: Sendable {
    let checkpoint: DeepseekOCRConfiguration
    public let generatedWindow: Int
    public let crops: CropLayout?
    public var context: Int { checkpoint.maxPositionEmbeddings }
    public var pageSize: Int { checkpoint.imageSize }
    public var pageSlots: Int { checkpoint.slots }
    public var imageTokenID: Int { checkpoint.imageTokenId }
    public var vocabulary: Int { checkpoint.text.vocabulary }

    public struct DecoderDimensions: Sendable {
      public let layers: Int
      public let width: Int
      public let heads: Int
      public let headWidth: Int
    }

    public var decoder: DecoderDimensions {
      let text = checkpoint.text
      return DecoderDimensions(
        layers: text.layers, width: text.width, heads: text.heads, headWidth: text.headDim)
    }

    public struct FeedForwardDimensions: Sendable {
      public let dense: Int
      public let intermediate: Int
      public let experts: Int
      public let routed: Int
      public let shared: Int
    }

    public var feedForward: FeedForwardDimensions {
      let text = checkpoint.text
      return FeedForwardDimensions(
        dense: text.intermediate,
        intermediate: text.expertIntermediate,
        experts: text.experts,
        routed: text.activeExperts,
        shared: text.sharedExperts)
    }

    public struct SamDimensions: Sendable {
      public let layers: Int
      public let width: Int
      public let heads: Int
      public let window: Int
      public let neck: Int
      public let downsample: Int
    }

    public var sam: SamDimensions {
      let source = checkpoint.sam
      return SamDimensions(
        layers: source.layers,
        width: source.width,
        heads: source.heads,
        window: source.window,
        neck: source.neck,
        downsample: source.downsampleChannels.reduce(0, +))
    }

    public struct ClipDimensions: Sendable {
      public let layers: Int
      public let width: Int
      public let heads: Int
    }

    public var clip: ClipDimensions {
      let source = checkpoint.clip
      return ClipDimensions(layers: source.layers, width: source.width, heads: source.heads)
    }
  }

  public static func matches(modelType: String?, architectures: [String]?) -> Bool {
    modelType == "unlimited_ocr" && architectures == ["UnlimitedOCRForCausalLM"]
  }

  public static func inspect(directory: URL) throws -> Geometry {
    let settings = try settings(at: directory)
    let checkpoint = settings.checkpoint
    let crops = settings.crops
    guard let window = checkpoint.referenceWindow else {
      throw ModelFactoryError.invalidConfiguration("Provide the Unlimited-OCR reference window.")
    }
    return Geometry(checkpoint: checkpoint, generatedWindow: window, crops: crops)
  }

  private struct ModelMetadata: Decodable {
    let configuration: DeepseekOCRConfiguration

    init(from decoder: Decoder) throws {
      let base = try BaseConfiguration(from: decoder)
      guard base.perLayerQuantization == nil else {
        throw ModelFactoryError.invalidConfiguration("Use floating-point Unlimited-OCR weights.")
      }
      configuration = try DeepseekOCRConfiguration(from: decoder, unlimited: true)
    }
  }

  private struct ProcessorMetadata: Decodable {
    let configuration: DeepseekOCRProcessorConfiguration

    init(from decoder: Decoder) throws {
      configuration = try DeepseekOCRProcessorConfiguration(from: decoder, unlimited: true)
    }
  }

  private struct ImageMetadata: Decodable {
    struct Size: Decodable {
      let height: Int
      let width: Int
    }

    let size: Size
    let imageProcessorType: String
    let doConvertRgb: Bool
    let doResize: Bool
    let resample: Int
    let doRescale: Bool
    let rescaleFactor: Double
    let doNormalize: Bool
    let imageMean: [Double]
    let imageStd: [Double]
    let backgroundColor: [Int]
    let cropToPatches: CheckpointFlag?
    let minPatches: Int?
    let maxPatches: Int?
    let tileSize: Int?

    func validate(pageSize: Int) throws {
      guard imageProcessorType == "UnlimitedOcrImageProcessor",
        doConvertRgb, doResize, resample == OCRShape.bicubic, doRescale,
        abs(rescaleFactor - 1.0 / OCRShape.byteScale) < OCRShape.rescaleTolerance, doNormalize,
        imageMean == [OCRShape.midpoint, OCRShape.midpoint, OCRShape.midpoint],
        imageStd == imageMean,
        backgroundColor == [OCRShape.background, OCRShape.background, OCRShape.background],
        size.height == pageSize, size.width == pageSize
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the Unlimited-OCR global image settings.")
      }
    }

    func cropLayout(pageSize: Int) throws -> CropLayout? {
      guard cropToPatches?.value == true else { return nil }
      guard let tileSize, let maxPatches, minPatches == OCRShape.firstCropCount,
        (pageSize == OCRShape.maximumPage && tileSize == OCRShape.tileSize
          && maxPatches == OCRShape.maximumTiles)
          || (pageSize == OCRShape.fixturePage && tileSize == OCRShape.fixtureTileSize
            && maxPatches == OCRShape.fixtureTiles)
      else {
        throw ModelFactoryError.invalidConfiguration("Check the Unlimited-OCR local crop settings.")
      }
      return CropLayout(tileSize: tileSize, maximumTiles: maxPatches)
    }
  }

  private struct Settings {
    let checkpoint: DeepseekOCRConfiguration
    let processor: DeepseekOCRProcessorConfiguration
    let crops: CropLayout?
  }

  private static func settings(at directory: URL) throws -> Settings {
    let decoder = JSONDecoder()
    let modelData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let processorData = try Data(
      contentsOf: directory.appendingPathComponent("processor_config.json"))
    let imageData = try Data(
      contentsOf: directory.appendingPathComponent("preprocessor_config.json"))
    let checkpoint = try decoder.decode(ModelMetadata.self, from: modelData).configuration
    let processor = try decoder.decode(ProcessorMetadata.self, from: processorData)
      .configuration
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let image = try decoder.decode(ImageMetadata.self, from: imageData)
    try image.validate(pageSize: checkpoint.imageSize)
    try checkpoint.validate(processor: processor)
    return Settings(
      checkpoint: checkpoint,
      processor: processor,
      crops: try image.cropLayout(pageSize: checkpoint.imageSize))
  }

  static func load(from directory: URL, tokenizerLoader: any TokenizerLoader) async throws
    -> sending ModelContext
  {
    let settings = try settings(at: directory)
    let checkpoint = settings.checkpoint
    let crops = settings.crops
    let processor = settings.processor
    let tokenizer = try await tokenizerLoader.load(from: directory)
    guard let pad = processor.padToken, let padID = tokenizer.convertTokenToId(pad),
      (OCRShape.firstContentID..<checkpoint.text.vocabulary).contains(padID),
      padID != checkpoint.imageTokenId
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Unlimited-OCR tokenizer pad token.")
    }
    let model = DeepseekOCR(checkpoint, unlimitedCrops: crops)
    try model.validate(tokenizer: tokenizer)
    try await loadWeights(modelDirectory: directory, model: model)
    return ModelContext(
      configuration: .init(directory: directory, eosTokenIds: [1]),
      model: model,
      processor: DeepseekOCRProcessor(
        processor, tokenizer: tokenizer, unlimitedBaseMode: true, unlimitedCrops: crops),
      tokenizer: tokenizer)
  }
}
