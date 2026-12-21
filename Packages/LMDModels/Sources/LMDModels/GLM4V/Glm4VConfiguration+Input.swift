//
//  Glm4VConfiguration+Input.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

extension Glm4VConfiguration {
  private var imageMarkers: [Int] { [imageStartTokenId, imageTokenId, imageEndTokenId] }

  private func validToken(_ token: Int) -> Bool {
    (0..<text.vocabSize).contains(token) && !videoMarkers.contains(token)
  }

  func validate(tokenizer: any Tokenizer) throws {
    let names = ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>"]
    for (name, id) in zip(names, imageMarkers) {
      guard tokenizer.convertTokenToId(name) == id, tokenizer.convertIdToToken(id) == name,
        id != tokenizer.unknownTokenId,
        tokenizer.encode(text: name, addSpecialTokens: false) == [id],
        tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) == name
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check GLM-4V tokenizer marker \(name).")
      }
    }
  }

  func prepare(
    _ input: UserInput, processor: GlmOcrProcessor, tokenizer: any Tokenizer
  ) throws -> LMInput {
    try Task.checkCancellation()
    guard input.images.count <= 1, input.videos.isEmpty, input.audios.isEmpty else {
      throw VLMError.processing("GLM-4V accepts text and at most one image.")
    }
    let messages = GlmOcrProcessor.recognitionMessages(
      for: input, tokenizer: tokenizer, imageOnlyPrompt: nil)
    let tokens = try tokenizer.applyChatTemplate(
      messages: messages, tools: input.tools, additionalContext: input.additionalContext)
    guard !tokens.isEmpty, tokens.count <= maxPositionEmbeddings,
      tokens.allSatisfy(validToken),
      tokens.filter({ imageMarkers.contains($0) })
        == (input.images.isEmpty ? [] : imageMarkers)
    else { throw VLMError.processing("Check the GLM-4V prompt length and media markers.") }
    guard let source = input.images.first else { return LMInput(tokens: MLXArray(tokens)) }
    guard let start = tokens.firstIndex(of: imageStartTokenId),
      tokens[start...].starts(with: imageMarkers)
    else { throw VLMError.processing("The GLM-4V template must delimit one image token.") }
    let image: CIImage
    do {
      image = try source.asCIImage()
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw VLMError.imageProcessingFailure("Cannot read the GLM-4V image.")
    }
    let (pixels, frame) = try processor.preprocess(
      images: [image], processing: input.processing)
    try Task.checkCancellation()
    var expanded = tokens
    let index = start + 1
    expanded.replaceSubrange(
      index...index,
      with: repeatElement(imageTokenId, count: frame.product / Glm4VLimits.patchesPerToken))
    guard expanded.count <= maxPositionEmbeddings else {
      throw VLMError.processing("The GLM-4V image and prompt exceed the context length.")
    }
    return LMInput(
      text: .init(tokens: MLXArray(expanded, [1, expanded.count])),
      image: .init(pixels: pixels, frames: [frame]))
  }

  func validate(input: LMInput, offset: Int) throws {
    let ids = input.text.tokens
    guard input.audio == nil, input.video == nil, input.text.masksNothing,
      ids.ndim == 1 || (ids.ndim == Glm4VLimits.matrixRank && ids.dim(0) == 1), ids.dtype.isInteger,
      ids.size > 0, offset >= 0, offset <= maxPositionEmbeddings - ids.size
    else { throw VLMError.processing("Check the GLM-4V input dimensions and context length.") }
    let tokens = ids.asArray(Int.self)
    guard
      tokens.allSatisfy(validToken)
    else {
      throw VLMError.processing("GLM-4V received invalid text or video tokens.")
    }
    guard let image = input.image else {
      guard !tokens.contains(where: imageMarkers.contains) else {
        throw VLMError.processing("Provide an image for the GLM-4V image markers.")
      }
      return
    }
    guard let frames = image.frames, frames.count == 1, let frame = frames.first,
      frame.t == 1, Glm4VLimits.frameSizes.contains(frame.h),
      Glm4VLimits.frameSizes.contains(frame.w),
      frame.h.isMultiple(of: Glm4VLimits.merge), frame.w.isMultiple(of: Glm4VLimits.merge),
      image.pixels.shape == [frame.product, Glm4VLimits.patchElements],
      image.pixels.dtype.isFloatingPoint,
      let start = tokens.firstIndex(of: imageStartTokenId),
      tokens.count(where: imageMarkers.contains) == frame.product / Glm4VLimits.patchesPerToken
        + Glm4VLimits.delimiters,
      tokens[start...].starts(
        with: [imageStartTokenId]
          + Array(repeating: imageTokenId, count: frame.product / Glm4VLimits.patchesPerToken)
          + [imageEndTokenId])
    else { throw VLMError.processing("GLM-4V requires one image grid and matching tokens.") }
  }
}
