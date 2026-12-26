//
//  DeepseekOCR2VisionConfiguration.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

// MARK: - DeepseekOCR2VisionConfiguration

/// Metadata for the SAM and Qwen2 stages of the DeepSeek-OCR-2 image encoder.
public struct DeepseekOCR2VisionConfiguration: Decodable, Sendable {
  public static let localTileSize = 768
  public static let maximumLocalTiles = 6
  public static let localTileSlots =
    (localTileSize / OCRShape.stride) * (localTileSize / OCRShape.stride)
  public static let maximumSourcePixels = 16_777_216
  public static let samScoreElements = OCRShape.scoreBlocks * OCRShape.kibibyte * OCRShape.kibibyte
  let sam: DeepseekOCRConfiguration.SAM
  let encoder: RotaryAttentionLayout
  let encoderTheta: Float
  public let pageSize: Int
  public let width: Int
  public let outputWidth: Int
  public let imageTokenID: Int
  let text: DeepseekOCRTextConfiguration
  let encoderLayers: Int
  let encoderNormEpsilon: Float
  public let encoderHeads: Int
  public let encoderIntermediate: Int
  var gridSide: Int { pageSize / OCRShape.stride }
  public var pageSlots: Int { gridSide * gridSide + 1 }
  public var contextLimit: Int { text.context }
  public var vocabularySize: Int { text.vocabulary }

  public struct SamDimensions: Sendable {
    public let width: Int
    public let heads: Int
    public let window: Int
    public let neck: Int
    public let downsample: Int
  }

  public var samDimensions: SamDimensions {
    SamDimensions(
      width: sam.width,
      heads: sam.heads,
      window: sam.window,
      neck: sam.neck,
      downsample: sam.downsampleChannels[0])
  }

  public struct QueryDimensions: Sendable {
    public let layers: Int
    public let heads: Int
    public let intermediate: Int
  }

  public var queryDimensions: QueryDimensions {
    QueryDimensions(layers: encoderLayers, heads: encoderHeads, intermediate: encoderIntermediate)
  }

  public struct DecoderDimensions: Sendable {
    public let layers: Int
    public let heads: Int
    public let headWidth: Int
    public let intermediate: Int
  }

  public var decoderDimensions: DecoderDimensions {
    DecoderDimensions(
      layers: text.layers,
      heads: text.heads,
      headWidth: text.headDim,
      intermediate: text.intermediate)
  }

  public struct ExpertDimensions: Sendable {
    public let count: Int
    public let routes: Int
    public let shared: Int
    public let intermediate: Int
  }

  public var expertDimensions: ExpertDimensions {
    ExpertDimensions(
      count: text.experts,
      routes: text.activeExperts,
      shared: text.sharedExperts,
      intermediate: text.expertIntermediate)
  }

  public static func matches(modelType: String?, architectures: [String]?) -> Bool {
    (modelType == "deepseekocr_2" || modelType == "deepseek_vl_v2")
      && architectures == ["DeepseekOCR2ForCausalLM"]
  }

  public static func contextLimit(for model: any LanguageModel) -> Int? {
    (model as? DeepseekOCR2)?.configuration.contextLimit
  }

  public func validate(processor: DeepseekOCRProcessorConfiguration) throws {
    guard processor.size == pageSize else {
      throw ModelFactoryError.invalidConfiguration(
        "Match the DeepSeek-OCR-2 processor and checkpoint page sizes.")
    }
  }

  func slotCount(for image: LMInput.ProcessedImage) throws -> Int {
    guard let tiles = image.localTiles else { return pageSlots }
    let cap = Self.maximumLocalTiles
    guard pageSize == OCRShape.maximumPage, (1...cap).contains(tiles.columns),
      (1...cap).contains(tiles.rows)
    else {
      throw VLMError.processing("Check the DeepSeek-OCR-2 local tile layout.")
    }
    let count = tiles.columns * tiles.rows
    let side = Self.localTileSize
    guard (OCRShape.firstCropCount...cap).contains(count),
      tiles.pixels.shape == [count, side, side, OCRShape.channels]
    else {
      throw VLMError.processing("Check the DeepSeek-OCR-2 local tile dimensions.")
    }
    return pageSlots + count * Self.localTileSlots
  }

  private struct Qwen: Decodable {
    enum CodingKeys: String, CodingKey {
      case dim, layers, heads
      case kvHeads = "kv_heads"
      case intermediateSize = "intermediate_size"
      case rmsNormEps = "rms_norm_eps"
      case ropeTheta = "rope_theta"
    }

    let dim: Int
    let layers: Int?
    let heads: Int?
    let kvHeads: Int?
    let intermediateSize: Int?
    let rmsNormEps: Float?
    let ropeTheta: Float?
  }

  private struct Width: Decodable {

    let sam: DeepseekOCRConfiguration.SAM
    let qwen: Qwen

    enum CodingKeys: String, CodingKey {
      case sam = "sam_vit_b"
      case qwen = "qwen2-0-5b"
    }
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
      case modelType = "model_type"
      case projectorType = "projector_type"
      case inputDim = "input_dim"
      case nEmbed = "n_embed"
    }

    let modelType: String
    let projectorType: String?
    let inputDim: Int
    let nEmbed: Int
  }

  private struct Metadata: Decodable {
    enum CodingKeys: String, CodingKey {
      case modelType = "model_type"
      case architectures
      case tileTag = "tile_tag"
      case candidateResolutions = "candidate_resolutions"
      case visionConfig = "vision_config"
      case languageConfig = "language_config"
      case projectorConfig = "projector_config"
      case imageTokenIndex = "image_token_index"
      case imageTokenId = "image_token_id"
      case quantization
      case quantizationConfig = "quantization_config"
    }

    let modelType: String
    let architectures: [String]
    let tileTag: String
    let candidateResolutions: [[Int]]
    let visionConfig: Vision
    let languageConfig: DeepseekOCRTextConfiguration
    let projectorConfig: Projector
    let imageTokenIndex: Int?
    let imageTokenId: Int?
    let quantization: BaseConfiguration.Quantization?
    let quantizationConfig: BaseConfiguration.Quantization?
  }

  private func validateEncoder(kv: Int, theta: Float) throws {
    let samLayers = sam.layers
    let layers = encoderLayers
    let heads = encoderHeads
    let epsilon = encoderNormEpsilon
    let intermediate = encoderIntermediate
    guard (1...OCRShape.encoderWidth).contains(width), (1...OCRShape.encoderHeads).contains(heads),
      (1...heads).contains(kv),
      width.isMultiple(of: heads), (width / heads).isMultiple(of: OCRShape.pair),
      heads.isMultiple(of: kv),
      (1...OCRShape.maximumLayers).contains(layers),
      (1...OCRShape.intermediateWidth).contains(intermediate),
      epsilon.isFinite, epsilon > 0, theta.isFinite, theta > 0,
      (sam.patchSize ?? OCRShape.samPatchSize) == OCRShape.samPatchSize,
      (1...OCRShape.maximumSAMWidth).contains(sam.width),
      (1...OCRShape.samHeads).contains(sam.heads), sam.width.isMultiple(of: sam.heads),
      (1...OCRShape.samDepth).contains(sam.layers), (1...OCRShape.samWindow).contains(sam.window),
      (1...OCRShape.maximumNeck).contains(sam.neck),
      sam.downsampleChannels.count == OCRShape.downsampleStages,
      (1...OCRShape.downsampleWidth).contains(sam.downsampleChannels[0]),
      [width, OCRShape.samOutputWidth].contains(sam.downsampleChannels[1]),
      sam.globalAttnIndexes.allSatisfy({ (0..<samLayers).contains($0) }),
      Set(sam.globalAttnIndexes).count == sam.globalAttnIndexes.count
    else {
      throw ModelFactoryError.invalidConfiguration("Check DeepSeek-OCR-2 SAM and Qwen2 dimensions.")
    }

  }
  public init(from decoder: any Decoder) throws {
    let metadata = try Metadata(from: decoder)
    try DeepseekOCRTextConfiguration.validateFullAttention(decoder)
    let vision = metadata.visionConfig
    let projector = metadata.projectorConfig
    let qwen = vision.width.qwen
    sam = vision.width.sam
    pageSize = vision.imageSize
    width = qwen.dim
    text = metadata.languageConfig
    outputWidth = text.width
    imageTokenID = metadata.imageTokenIndex ?? metadata.imageTokenId ?? OCRShape.imageToken
    let layers = qwen.layers ?? OCRShape.maximumLayers
    let heads = qwen.heads ?? OCRShape.encoderHeads
    let kv = qwen.kvHeads ?? OCRShape.keyValueHeads
    let intermediate = qwen.intermediateSize ?? OCRShape.intermediateWidth
    let epsilon = qwen.rmsNormEps ?? OCRShape.epsilon
    let theta = qwen.ropeTheta ?? OCRShape.ropeBase
    encoderLayers = layers
    encoderNormEpsilon = epsilon
    encoderHeads = heads
    encoderIntermediate = intermediate
    guard Self.matches(modelType: metadata.modelType, architectures: metadata.architectures),
      metadata.tileTag == "2D",
      metadata.quantization == nil, metadata.quantizationConfig == nil,
      vision.modelType == "vision", vision.modelName == "deepencoderv2",
      (OCRShape.stride...OCRShape.maximumPage).contains(pageSize),
      pageSize.isMultiple(of: OCRShape.stride),
      metadata.candidateResolutions == [[pageSize, pageSize]],
      projector.modelType == "mlp_projector",
      (projector.projectorType ?? "linear") == "linear",
      projector.inputDim == width, projector.nEmbed == outputWidth,
      (OCRShape.firstContentID..<text.vocabulary).contains(imageTokenID),
      (pageSize / OCRShape.stride) * (pageSize / OCRShape.stride) + OCRShape.specialTokens
        < text.context,
      metadata.imageTokenId == nil || metadata.imageTokenId == imageTokenID
    else {
      throw ModelFactoryError.invalidConfiguration("Check the DeepSeek-OCR-2 vision metadata.")
    }
    encoder = RotaryAttentionLayout(
      hiddenSize: width,
      heads: heads,
      keyValueHeads: kv,
      headDimension: width / heads,
      bias: true)
    encoderTheta = theta
    try validateEncoder(kv: kv, theta: theta)
  }
}

// MARK: - DeepseekOCR2QueryEncoder

final class DeepseekOCR2QueryEncoder: Module {
  private let layers: [RotaryDecoderLayer]
  private let rope: RoPE
  private let norm: RMSNorm
  @ParameterInfo(key: "query_1024") private var globalQueries: MLXArray
  @ParameterInfo(key: "query_768") private var tileQueries: MLXArray
  private let width: Int

  init(_ config: DeepseekOCR2VisionConfiguration) {
    width = config.width
    let globalCount = config.gridSide * config.gridSide
    _globalQueries.wrappedValue = MLXArray.zeros([globalCount, config.width])
    _tileQueries.wrappedValue = MLXArray.zeros([
      DeepseekOCR2VisionConfiguration.localTileSlots, config.width,
    ])
    layers = (0..<config.encoderLayers).map { _ in
      RotaryDecoderLayer(
        config.encoder,
        epsilon: config.encoderNormEpsilon,
        mlp: GatedMLP(
          dimensions: config.width, hiddenDimensions: config.encoderIntermediate))
    }
    rope = RoPE(dimensions: config.encoder.headDimension, base: config.encoderTheta)
    norm = RMSNorm(dimensions: width, eps: config.encoderNormEpsilon)
  }

  // Every row reads all image keys. Only query rows read query keys up to their own position.
  static func attentionMask(imageRows: Int, queryRows: Int, dtype: DType) -> MLXArray {
    let positions = MLXArray.arange(imageRows + queryRows)
    let rows = positions[0..., .newAxis]
    let keys = positions[.newAxis, 0...]
    let visible = (keys .< imageRows) .|| ((rows .>= imageRows) .&& (keys .<= rows))
    return MLX.where(visible, MLXArray(0, dtype: dtype), MLXArray(-Float.infinity, dtype: dtype))
  }

  func callAsFunction(_ image: MLXArray) throws -> MLXArray {
    guard image.ndim == OCRShape.sequenceRank, image.dim(0) == 1,
      image.dim(OCRShape.widthAxis) == width
    else {
      throw VLMError.processing("Check the DeepSeek-OCR-2 SAM feature dimensions.")
    }
    let count = image.dim(1)
    let queries: MLXArray
    switch count {
    case globalQueries.dim(0): queries = globalQueries
    case tileQueries.dim(0): queries = tileQueries
    default: throw VLMError.processing("Use a DeepSeek-OCR-2 global or local feature grid.")
    }
    var hidden = concatenated([image, queries.asType(image.dtype)[.newAxis]], axis: 1)
    let mask = Self.attentionMask(imageRows: count, queryRows: count, dtype: hidden.dtype)
    for layer in layers {
      try Task.checkCancellation()
      hidden = layer(hidden, mask: .array(mask), cache: nil) { [rope] rows in
        rope(rows, offset: 0)
      }
      try checkedEval(hidden)
    }
    return norm(hidden[0..., count..., 0...])
  }
}

// MARK: - DeepseekOCR2VisionTower

final class DeepseekOCR2VisionTower: Module {
  @ModuleInfo(key: "qwen2_encoder") var qwen2Encoder: DeepseekOCR2QueryEncoder

  init(_ config: DeepseekOCR2VisionConfiguration) {
    _qwen2Encoder.wrappedValue = DeepseekOCR2QueryEncoder(config)
  }
}

// MARK: - DeepseekOCR2Projector

final class DeepseekOCR2Projector: Module {
  let layers: Linear

  init(_ config: DeepseekOCR2VisionConfiguration) {
    layers = Linear(config.width, config.outputWidth)
  }
}

// MARK: - DeepseekOCR2PageEncoder

/// The vision stages for the local tiles and one global page.
final class DeepseekOCR2PageEncoder: Module {
  @ModuleInfo(key: "sam_model") var samModel: DeepseekOCRSAM
  @ModuleInfo(key: "vision_model") var visionModel: DeepseekOCR2VisionTower
  let projector: DeepseekOCR2Projector
  @ParameterInfo(key: "view_separator") var viewSeparator: MLXArray
  let configuration: DeepseekOCR2VisionConfiguration

  init(_ config: DeepseekOCR2VisionConfiguration) {
    configuration = config
    _samModel.wrappedValue = DeepseekOCRSAM(
      config.sam, imageSize: config.pageSize, outputChannels: config.width)
    _visionModel.wrappedValue = DeepseekOCR2VisionTower(config)
    projector = DeepseekOCR2Projector(config)
    _viewSeparator.wrappedValue = MLXArray.zeros([config.outputWidth])
  }

  private func features(_ pixels: MLXArray, size: Int) throws -> MLXArray {
    guard pixels.shape == [1, size, size, OCRShape.channels],
      [.float16, .bfloat16, .float32].contains(pixels.dtype)
    else { throw VLMError.processing("Provide one normalized DeepSeek-OCR-2 global page.") }
    try Task.checkCancellation()
    let features = try samModel(pixels).reshaped(1, -1, configuration.width)
    let queries = try visionModel.qwen2Encoder(features)
    return projector.layers(queries).reshaped(-1, configuration.outputWidth)
  }

  func callAsFunction(_ image: LMInput.ProcessedImage) throws -> MLXArray {
    _ = try configuration.slotCount(for: image)
    var views: [MLXArray] = []
    if let tiles = image.localTiles {
      for index in 0..<tiles.pixels.dim(0) {
        let tile = tiles.pixels[index..<index + 1]
        let rows = try features(tile, size: DeepseekOCR2VisionConfiguration.localTileSize)
        try checkedEval(rows)
        views.append(rows)
      }
    }
    let global = try features(image.pixels, size: configuration.pageSize)
    let separator = viewSeparator.asType(global.dtype).reshaped(1, configuration.outputWidth)
    return concatenated(views + [global, separator], axis: 0)
  }
}

// MARK: - DeepseekOCR2GlobalPage

enum DeepseekOCR2GlobalPage {
  static func pixels(_ source: CIImage, configuration: DeepseekOCR2VisionConfiguration) throws
    -> MLXArray
  {
    try Task.checkCancellation()
    let size = source.extent.size
    guard size.width.isFinite, size.height.isFinite, size.width >= 1, size.height >= 1,
      size.width * size.height <= CGFloat(DeepseekOCR2VisionConfiguration.maximumSourcePixels)
    else {
      throw VLMError.imageProcessingFailure(
        "Provide a DeepSeek-OCR-2 page of at most 16,777,216 pixels.")
    }
    let side = CGFloat(configuration.pageSize)
    let scale = side / max(size.width, size.height)
    let width = max(1, (size.width * scale).rounded(.toNearestOrEven))
    let height = max(1, (size.height * scale).rounded(.toNearestOrEven))
    let origin = source.extent.origin
    let originTransform = CGAffineTransform(translationX: -origin.x, y: -origin.y)
    let image = MediaProcessing.inSRGBToneCurveSpace(source.transformed(by: originTransform))
    let resized = MediaProcessing.resampleBicubic(image, to: CGSize(width: width, height: height))
    let fill = CGFloat(OCRShape.background) / CGFloat(OCRShape.byteScale)
    let background = CIImage(color: CIColor(red: fill, green: fill, blue: fill))
      .cropped(to: CGRect(x: 0, y: 0, width: side, height: side))
    let placement = CGAffineTransform(
      translationX: ((side - width) / CGFloat(OCRShape.halves)).rounded(.down),
      y: side - height - ((side - height) / CGFloat(OCRShape.halves)).rounded(.down))
    let page = MediaProcessing.normalize(
      resized.transformed(by: placement).composited(over: background),
      mean: OCRShape.normalization,
      std: OCRShape.normalization)
    return MediaProcessing.asMLXArray(page).transposed(axes: OCRShape.channelsLast).asType(
      .bfloat16)
  }

  static func prepare(
    _ source: CIImage, configuration: DeepseekOCR2VisionConfiguration
  ) throws -> LMInput.ProcessedImage {
    let global = try pixels(source, configuration: configuration)
    let side = configuration.gridSide
    let tileSize = DeepseekOCR2VisionConfiguration.localTileSize
    let size = source.extent.size
    guard size.width > CGFloat(tileSize) || size.height > CGFloat(tileSize) else {
      return .init(pixels: global, frames: [THW(1, side, side)])
    }
    guard configuration.pageSize == OCRShape.maximumPage else {
      throw VLMError.imageProcessingFailure(
        "Use the 1024-pixel DeepSeek-OCR-2 checkpoint for local crops.")
    }
    let offset = source.extent.origin
    let translated = source.transformed(
      by: CGAffineTransform(translationX: -offset.x, y: -offset.y))
    let tiles = try DeepseekOCRProcessor.localTiles(
      for: MediaProcessing.inSRGBToneCurveSpace(translated),
      size: tileSize,
      maximumTiles: DeepseekOCR2VisionConfiguration.maximumLocalTiles)
    return .init(pixels: global, frames: [THW(1, side, side)], localTiles: tiles)
  }
}
