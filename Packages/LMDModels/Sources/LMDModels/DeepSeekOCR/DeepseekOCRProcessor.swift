//
//  DeepseekOCRProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

func deepseekOCRMarker(using tokenizer: any Tokenizer, model: String) throws -> Int {
  let name = "<image>"
  guard let id = tokenizer.convertTokenToId(name), id != tokenizer.unknownTokenId,
    id > 1, id <= Int32.max,
    tokenizer.convertIdToToken(id) == name,
    tokenizer.encode(text: name, addSpecialTokens: false) == [id],
    tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) == name
  else { throw ModelFactoryError.invalidConfiguration("\(model) requires a single <image> token.") }
  return id
}
func deepseekOCRPrompt(_ input: UserInput, tokenizer: any Tokenizer, model: String) throws -> String
{
  let messages = GlmOcrProcessor.recognitionMessages(
    for: input, tokenizer: tokenizer, imageOnlyPrompt: "Convert the document to markdown.")
  guard messages.count == 1, messages[0]["role"] as? String == "user",
    let parts = messages[0]["content"] as? [MLXLMCommon.Message],
    parts.count(where: { ["image", "image_url"].contains($0["type"] as? String ?? "") }) == 1
  else { throw VLMError.processing("Use one user message with a single \(model) page.") }
  return parts.compactMap { $0["text"] as? String }.joined()
}

// MARK: - DeepseekOCRProcessor

public struct DeepseekOCRProcessor: UserInputProcessor {
  public let config: DeepseekOCRProcessorConfiguration
  private let tokenizer: any Tokenizer
  private let unlimitedBaseMode: Bool
  private let unlimitedCrops: UnlimitedOCRBase.CropLayout?

  public init(_ config: DeepseekOCRProcessorConfiguration, tokenizer: any Tokenizer) {
    self.init(config, tokenizer: tokenizer, unlimitedBaseMode: false)
  }

  init(
    _ config: DeepseekOCRProcessorConfiguration,
    tokenizer: any Tokenizer,
    unlimitedBaseMode: Bool,
    unlimitedCrops: UnlimitedOCRBase.CropLayout? = nil
  ) {
    self.config = config
    self.tokenizer = tokenizer
    self.unlimitedBaseMode = unlimitedBaseMode
    self.unlimitedCrops = unlimitedCrops
  }

  private func page(_ input: UserInput, cropLayout: UnlimitedOCRBase.CropLayout?) throws
    -> LMInput.ProcessedImage
  {
    let source: CIImage
    do {
      source = try input.images[0].asCIImage()
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw VLMError.imageProcessingFailure("Cannot read the DeepSeek-OCR image.")
    }
    let size = source.extent.size
    let tileSize = cropLayout?.tileSize ?? OCRShape.tileSize
    let oversized =
      (!unlimitedBaseMode || cropLayout != nil)
      && (size.width > CGFloat(tileSize) || size.height > CGFloat(tileSize))
    guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height > 0 else {
      throw VLMError.imageProcessingFailure("DeepSeek-OCR requires a page with finite dimensions.")
    }
    if unlimitedBaseMode, size.width * size.height > CGFloat(UnlimitedOCRBase.maximumSourcePixels) {
      throw VLMError.imageProcessingFailure(
        "Use an Unlimited-OCR base page within the source pixel limit.")
    }
    guard !oversized || cropLayout != nil || config.size == OCRShape.maximumPage else {
      throw VLMError.imageProcessingFailure(
        "Use the 1024-pixel DeepSeek-OCR encoder for local crops.")
    }
    // Match the single global view. Preserve the aspect ratio and center the resized page.
    let side = CGFloat(config.size)
    let scale = side / max(size.width, size.height)
    let square = unlimitedBaseMode && cropLayout == nil && config.size <= OCRShape.tileSize
    let width = square ? side : max(1, (size.width * scale).rounded(.toNearestOrEven))
    let height = square ? side : max(1, (size.height * scale).rounded(.toNearestOrEven))
    let origin = source.extent.origin
    let image = MediaProcessing.inSRGBToneCurveSpace(
      source.transformed(
        by: CGAffineTransform(translationX: -origin.x, y: -origin.y)))
    let resized = MediaProcessing.resampleBicubic(image, to: CGSize(width: width, height: height))
    let fill = CGFloat(OCRShape.background) / CGFloat(OCRShape.byteScale)
    let background = CIImage(color: CIColor(red: fill, green: fill, blue: fill))
      .cropped(to: CGRect(x: 0, y: 0, width: side, height: side))
    let centered = resized.transformed(
      by: CGAffineTransform(
        translationX: ((side - width) / CGFloat(OCRShape.halves)).rounded(.toNearestOrEven),
        y: side - height - ((side - height) / CGFloat(OCRShape.halves)).rounded(.toNearestOrEven)))
    let pixels = Self.pixelTensor(centered.composited(over: background))
    let tiles =
      try oversized
      ? Self.localTiles(
        for: image, size: tileSize, maximumTiles: cropLayout?.maximumTiles ?? OCRShape.defaultTiles)
      : nil
    return .init(
      pixels: pixels,
      frames: [THW(1, config.size / OCRShape.stride, config.size / OCRShape.stride)],
      localTiles: tiles)
  }

  private static func pixelTensor(_ image: CIImage) -> MLXArray {
    let pixels = MediaProcessing.normalize(
      image, mean: OCRShape.normalization, std: OCRShape.normalization)
    return MediaProcessing.asMLXArray(pixels).transposed(axes: OCRShape.channelsLast).asType(
      .bfloat16)
  }

  static func localTiles(
    for image: CIImage, size: Int, maximumTiles: Int = OCRShape.defaultTiles
  ) throws -> LMInput.ProcessedImage.LocalTiles {
    let width = Double(image.extent.width)
    let height = Double(image.extent.height)
    let aspect = width / height
    var grid = (columns: OCRShape.firstCropCount, rows: 1)
    var best = Double.infinity
    for count in OCRShape.firstCropCount...maximumTiles {
      for columns in 1...count where count.isMultiple(of: columns) {
        let rows = count / columns
        let error = abs(aspect - Double(columns) / Double(rows))
        if error < best
          || (error == best && width * height > Double(count * size * size) / OCRShape.halves)
        {
          grid = (columns, rows)
          best = error
        }
      }
    }
    let resized = MediaProcessing.resampleBicubic(
      image, to: CGSize(width: size * grid.columns, height: size * grid.rows))
    let origin = resized.extent.origin
    var tiles: [MLXArray] = []
    for row in 0..<grid.rows {
      for column in 0..<grid.columns {
        try Task.checkCancellation()
        let x = origin.x + CGFloat(column * size)
        let y = origin.y + CGFloat((grid.rows - row - 1) * size)
        let crop = resized.cropped(
          to: CGRect(x: x, y: y, width: CGFloat(size), height: CGFloat(size))
        )
        .transformed(by: CGAffineTransform(translationX: -x, y: -y))
        tiles.append(pixelTensor(crop))
      }
    }
    return .init(pixels: concatenated(tiles, axis: 0), columns: grid.columns, rows: grid.rows)
  }

  public func prepare(input: UserInput) throws -> LMInput {
    try Task.checkCancellation()
    guard input.images.count == 1, input.videos.isEmpty, input.audios.isEmpty,
      input.tools?.isEmpty != false
    else {
      throw VLMError.processing("Provide one DeepSeek-OCR page without tools, audio or video.")
    }
    let prompt = try deepseekOCRPrompt(input, tokenizer: tokenizer, model: "DeepSeek-OCR")
    let id = try deepseekOCRMarker(using: tokenizer, model: "DeepSeek-OCR")
    let suffix = tokenizer.encode(
      text: unlimitedBaseMode ? prompt : "\n" + prompt, addSpecialTokens: false)
    guard !prompt.contains("<image>"), !suffix.contains(id), !suffix.isEmpty else {
      throw VLMError.processing("Send the image separately and omit <image> from the prompt.")
    }
    let cropLayout: UnlimitedOCRBase.CropLayout?
    if unlimitedBaseMode, let option = input.additionalContext?[UnlimitedOCRBase.cropContextKey] {
      guard let enabled = option as? Bool, !enabled || unlimitedCrops != nil else {
        throw VLMError.processing("Use validated Unlimited-OCR local crop settings.")
      }
      cropLayout = enabled ? unlimitedCrops : nil
    } else {
      cropLayout = nil
    }
    let image = try page(input, cropLayout: cropLayout)
    let cropSlots =
      try image.localTiles.map { tiles in
        try DeepseekOCR.tileGeometry(
          tiles, maximumTiles: cropLayout?.maximumTiles ?? OCRShape.defaultTiles
        ).slots
      } ?? 0
    let slots = config.slots + cropSlots
    let ids = [0] + Array(repeating: id, count: slots) + suffix
    try Task.checkCancellation()
    return LMInput(
      text: .init(tokens: MLXArray(ids, [1, ids.count])),
      image: image)
  }
}
