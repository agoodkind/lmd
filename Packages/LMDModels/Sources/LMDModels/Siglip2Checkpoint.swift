//
//  Siglip2Checkpoint.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// Copyright © 2026 MLX Swift LM Contributors.

import Foundation
import MLXLMCommon
import MLXVLM

public struct Siglip2Checkpoint: Sendable {
  private enum Defaults {
    static let imageSize = 224
    static let patchSize = 16
    static let maximumPatches = 4_096
    static let textLength = 64
    static let hiddenSize = 768
    static let intermediateSize = 3_072
    static let depth = 12
    static let channels = 3
    static let patches = 256
    static let epsilon: Float = 1e-6
    static let maximumHidden = 16_384
    static let maximumIntermediate = 65_536
    static let maximumDepth = 128
    static let maximumScale = 100.0
    static let minimumScale = 0.000001
    static let precision = 0.00001
    static let maximumPatch = 64
    static let divisor = 2.0
  }

  private enum Switch: Decodable {
    case enabled
    case disabled

    init(from decoder: Decoder) throws {
      if try decoder.singleValueContainer().decode(Bool.self) {
        self = .enabled
      } else {
        self = .disabled
      }
    }
  }

  public enum Error: Swift.Error, LocalizedError {
    case unsupportedCheckpoint, unsupportedInput, invalidEmbedding

    public var errorDescription: String? {
      switch self {
      case .unsupportedCheckpoint:
        "Provide a floating-point fixed SigLIP or SigLIP2 NaFlex checkpoint."
      case .unsupportedInput: "Provide one image or one supported text input per SigLIP2 item."
      case .invalidEmbedding: "SigLIP2 returned an invalid embedding."
      }
    }
  }

  public let vision: Siglip2NaFlex.Configuration
  public let text: Text?
  private let processor: ImageProcessor
  public var isFixed: Bool { processor.isFixed }

  public func prepare(_ image: UserInput.Image) throws -> Siglip2Patches {
    try processor.prepare(image)
  }

  public init(configuration data: Data, processor processorData: Data) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let metadata = try decoder.decode(Metadata.self, from: data)
    if metadata.modelType == "siglip" {
      let fixed = try decoder.decode(FixedMetadata.self, from: data).visionConfig
      let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
      let side = fixed.imageSize ?? Defaults.imageSize
      let patch = metadata.visionConfig.patchSize ?? Defaults.patchSize
      guard metadata.architectures == nil || metadata.architectures == ["SiglipModel"],
        base.perLayerQuantization == nil, fixed.numPatches == nil,
        (1...Defaults.maximumPatches).contains(side),
        (1...Defaults.maximumPatch).contains(patch), side.isMultiple(of: patch)
      else { throw Error.unsupportedCheckpoint }
      let grid = side / patch
      let config = try metadata.visionConfig.validated(fixedPatches: grid * grid)
      let options = try decoder.decode(FixedProcessor.self, from: processorData)
      try options.validate(
        side: side,
        patchSize: patch)
      vision = config
      self.processor = .fixed(options, patch)
      text = nil
      return
    }
    guard metadata.modelType == "siglip2", metadata.architectures == ["Siglip2Model"],
      metadata.quantization == nil
    else { throw Error.unsupportedCheckpoint }
    let config = try metadata.visionConfig.validated()
    let options = try decoder.decode(Processor.self, from: processorData)
    try options.validate(patchSize: config.patchSize)
    vision = config
    self.processor = .naFlex(options)
    text = metadata.textConfig
  }
}

// MARK: - Siglip2Checkpoint.Text

extension Siglip2Checkpoint {
  public struct Text: Decodable, Sendable {
    let modelType: String
    public let vocabSize: Int
    let hiddenSize: Int?
    let intermediateSize: Int?
    let numHiddenLayers: Int?
    let numAttentionHeads: Int?
    let maxPositionEmbeddings: Int?
    let hiddenAct: String?
    let layerNormEps: Float?
    let projectionSize: Int?

    public var length: Int { maxPositionEmbeddings ?? Defaults.textLength }
    public var outputSize: Int { projectionSize ?? (hiddenSize ?? Defaults.hiddenSize) }

    public var layers: Siglip2NaFlex.Configuration {
      .init(
        hiddenSize: hiddenSize ?? Defaults.hiddenSize,
        intermediateSize: intermediateSize ?? Defaults.intermediateSize,
        numHiddenLayers: numHiddenLayers ?? Defaults.depth,
        numAttentionHeads: numAttentionHeads ?? Defaults.depth,
        numChannels: 0,
        numPatches: 0,
        patchSize: 0,
        layerNormEps: layerNormEps ?? Defaults.epsilon)
    }

    public func validate(visionWidth: Int) throws {
      let config = layers
      guard modelType == "siglip2_text_model", outputSize == visionWidth,
        hiddenAct == nil || hiddenAct == "gelu_pytorch_tanh",
        (1...Int(Int32.max)).contains(vocabSize), (1...Defaults.textLength).contains(length),
        (1...Defaults.maximumHidden).contains(config.hiddenSize),
        (1...Defaults.maximumIntermediate).contains(config.intermediateSize),
        (1...Defaults.maximumDepth).contains(config.numHiddenLayers),
        config.numAttentionHeads > 0,
        config.hiddenSize.isMultiple(of: config.numAttentionHeads),
        config.layerNormEps.isFinite, config.layerNormEps > 0
      else { throw Siglip2Checkpoint.Error.unsupportedCheckpoint }
    }
  }

  private struct Metadata: Decodable {
    let modelType: String
    let architectures: [String]?
    let visionConfig: Vision
    let textConfig: Text?
    let quantization: BaseConfiguration.Quantization?

    struct Vision: Decodable {
      let modelType: String
      let hiddenSize: Int?
      let intermediateSize: Int?
      let numHiddenLayers: Int?
      let numAttentionHeads: Int?
      let numChannels: Int?
      let numPatches: Int?
      let patchSize: Int?
      let layerNormEps: Float?
      let hiddenAct: String?
      let visionUseHead: Switch?

      func validated(fixedPatches: Int? = nil) throws -> Siglip2NaFlex.Configuration {
        let config = Siglip2NaFlex.Configuration(
          hiddenSize: hiddenSize ?? Defaults.hiddenSize,
          intermediateSize: intermediateSize ?? Defaults.intermediateSize,
          numHiddenLayers: numHiddenLayers ?? Defaults.depth,
          numAttentionHeads: numAttentionHeads ?? Defaults.depth,
          numChannels: numChannels ?? Defaults.channels,
          numPatches: fixedPatches ?? numPatches ?? Defaults.patches,
          patchSize: patchSize ?? Defaults.patchSize,
          layerNormEps: layerNormEps ?? Defaults.epsilon)
        let edge = Int(Double(max(0, config.numPatches)).squareRoot())
        let visionType = fixedPatches == nil ? "siglip2_vision_model" : "siglip_vision_model"
        guard modelType == visionType, visionUseHead != .disabled,
          hiddenAct == nil || hiddenAct == "gelu_pytorch_tanh",
          (1...Defaults.maximumHidden).contains(config.hiddenSize),
          (1...Defaults.maximumIntermediate).contains(config.intermediateSize),
          (1...Defaults.maximumDepth).contains(config.numHiddenLayers),
          config.numAttentionHeads > 0,
          config.hiddenSize.isMultiple(of: config.numAttentionHeads),
          config.numChannels == Defaults.channels,
          (1...Defaults.maximumPatch).contains(config.patchSize),
          (1...Defaults.maximumPatches).contains(config.numPatches),
          edge * edge == config.numPatches,
          config.layerNormEps.isFinite, config.layerNormEps > 0
        else { throw Error.unsupportedCheckpoint }
        return config
      }
    }
  }

  private struct FixedMetadata: Decodable {
    let visionConfig: Vision

    struct Vision: Decodable {
      let imageSize: Int?
      let numPatches: Int?
    }
  }
}

// MARK: - Siglip2Checkpoint.ImageProcessor

extension Siglip2Checkpoint {
  private enum ImageProcessor: Sendable {
    case naFlex(Processor)
    case fixed(FixedProcessor, Int)

    var isFixed: Bool {
      if case .fixed = self { return true }
      return false
    }

    func prepare(_ image: UserInput.Image) throws -> Siglip2Patches {
      switch self {
      case .naFlex(let processor): try processor.prepare(image)
      case let .fixed(processor, patch):
        try processor.prepare(
          image,
          patchSize: patch)
      }
    }
  }

  private struct FixedProcessor: Decodable, Sendable {
    struct Size: Decodable, Sendable {
      let height: Int
      let width: Int
      let shortestEdge: Int?
      let longestEdge: Int?
    }

    let imageProcessorType: String
    let processorClass: String?
    let size: Size
    let patchSize: Int?
    let maxNumPatches: Int?
    let imageMean: [Float]
    let imageStd: [Float]
    let rescaleFactor: Float
    let resample: Int
    let doResize: Bool
    let doNormalize: Bool
    let doRescale: Bool
    let doConvertRgb: Switch?
    let doCenterCrop: Switch?
    let doPad: Switch?

    func validate(side: Int, patchSize: Int) throws {
      guard ["SiglipImageProcessor", "SiglipImageProcessorFast"].contains(imageProcessorType),
        processorClass == nil || processorClass == "SiglipProcessor",
        size.height == side, size.width == side, size.shortestEdge == nil, size.longestEdge == nil,
        self.patchSize == nil || self.patchSize == patchSize, maxNumPatches == nil,
        doConvertRgb != .disabled, doCenterCrop != .enabled, doPad != .enabled,
        imageMean.count == Defaults.channels, imageStd.count == Defaults.channels,
        imageMean.allSatisfy(\.isFinite),
        imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
        rescaleFactor.isFinite, rescaleFactor > 0,
        ResampleFilter(rawValue: resample) != nil, doResize, doNormalize, doRescale
      else { throw Error.unsupportedCheckpoint }
    }

    func prepare(_ image: UserInput.Image, patchSize: Int) throws -> Siglip2Patches {
      guard let filter = ResampleFilter(rawValue: resample) else {
        throw Error.unsupportedCheckpoint
      }
      let source = try RGB8Image(image)
      let resized = source.resized(width: size.width, height: size.height, filter: filter)
      let patches = (size.width / patchSize) * (size.height / patchSize)
      return siglip2Patches(
        [resized],
        patchSize: patchSize,
        maxPatches: patches,
        table: normalizationTable(mean: imageMean, std: imageStd, rescale: rescaleFactor))
    }
  }

  private static func normalizationTable(mean: [Float], std: [Float], rescale: Float) -> [Float] {
    (0..<Defaults.channels).flatMap { channel in
      (0...Int(UInt8.max)).map { value in (Float(value) * rescale - mean[channel]) / std[channel] }
    }
  }

  private struct Processor: Decodable, Sendable {
    let imageProcessorType: String
    let patchSize: Int
    let maxNumPatches: Int
    let imageMean: [Float]
    let imageStd: [Float]
    let rescaleFactor: Float
    let resample: Int
    let doResize: Bool
    let doNormalize: Bool
    let doRescale: Bool

    func validate(patchSize: Int) throws {
      guard ["Siglip2ImageProcessor", "Siglip2ImageProcessorFast"].contains(imageProcessorType),
        self.patchSize == patchSize, (1...Defaults.maximumPatches).contains(maxNumPatches),
        imageMean.count == Defaults.channels, imageStd.count == Defaults.channels,
        imageMean.allSatisfy(\.isFinite),
        imageStd.allSatisfy({ $0.isFinite && $0 > 0 }),
        rescaleFactor.isFinite, rescaleFactor > 0,
        resample == ResampleFilter.bilinear.rawValue, doResize, doNormalize, doRescale
      else { throw Error.unsupportedCheckpoint }
    }

    func prepare(_ image: UserInput.Image) throws -> Siglip2Patches {
      let source = try RGB8Image(image)
      guard source.width > 0, source.height > 0 else { throw Error.unsupportedInput }
      func patches(_ pixels: Int, scale: Double) -> Int {
        max(1, Int(ceil(Double(pixels) * scale / Double(patchSize))))
      }
      // Find the largest scale that fits the patch budget.
      var low = Defaults.minimumScale
      var high = Defaults.maximumScale
      while high - low >= Defaults.precision {
        let middle = (low + high) / Defaults.divisor
        if patches(source.width, scale: middle) <= maxNumPatches
          / patches(source.height, scale: middle)
        {
          low = middle
        } else {
          high = middle
        }
      }
      let width = patches(source.width, scale: low)
      let height = patches(source.height, scale: low)
      guard width <= maxNumPatches / height else { throw Error.unsupportedInput }
      let resized = source.resized(
        width: width * patchSize, height: height * patchSize, filter: .bilinear)
      let table = normalizationTable(mean: imageMean, std: imageStd, rescale: rescaleFactor)
      return siglip2Patches(
        [resized],
        patchSize: patchSize,
        maxPatches: width * height,
        table: table)
    }
  }
}
