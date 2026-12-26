//
//  Gemma4VideoPrompt.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "Gemma4VideoPrompt")

/// Prepares video frames in small groups before the remaining text.
/// Upstream encodes all frames together, includes their padding and scores every position.
final class Gemma4VideoPrompt: Module, LanguageModel, SuppressedTokensProviding {
  private struct Segment {
    let end: Int
    var image: LMInput.ProcessedImage?
    var video: LMInput.ProcessedVideo?
  }

  private static let framesPerPass = 4
  private let model: Gemma4

  init(_ model: Gemma4) {
    self.model = model
    super.init()
  }

  static func target(for model: any LanguageModel) -> any LanguageModel {
    guard let gemma = model as? Gemma4 else { return model }
    return Gemma4VideoPrompt(gemma)
  }

  var suppressedTokenIds: Set<Int> {
    get { model.suppressedTokenIds }
    set { model.suppressedTokenIds = newValue }
  }

  func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
    try model.newCache(parameters: parameters)
  }

  func prepare(
    _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
  ) throws -> PrepareResult {
    guard let video = input.video, let sizes = video.frames else {
      return try model.prepare(input, cache: cache, state: state, prefill: prefill)
    }
    let tokens = input.text.tokens.reshaped(1, -1)
    let total = tokens.dim(1)
    let segments = try segments(
      tokens.asArray(Int.self), video: video, sizes: sizes, image: input.image)
    var silent = prefill
    silent.progress = nil
    var start = 0
    for segment in segments {
      try Task.checkCancellation()
      let output = try model.prepare(
        LMInput(
          text: .init(tokens: tokens[0..., start..<segment.end]),
          image: segment.image,
          video: segment.video
        ),
        cache: cache,
        state: state,
        prefill: silent
      )
      start = segment.end
      if start == total {
        prefill.progress?(total, total)
        return output
      }
      // Evaluate only the cache. MLX does not compute the discarded scores.
      eval(cache)
      prefill.progress?(start, total)
    }
    log.debug(
      "video.frames_prepared passes=\(segments.count, privacy: .public) positions=\(start, privacy: .public)"
    )
    let prepared = start
    var remainder = prefill
    remainder.progress = { processed, _ in prefill.progress?(prepared + processed, total) }
    return try model.prepare(
      LMInput(tokens: tokens[0..., prepared...]), cache: cache, state: state, prefill: remainder)
  }

  func callAsFunction(
    _ input: LMInput.Text, cache: [any KVCache]?, state: LMOutput.State?
  ) -> LMOutput {
    model(input, cache: cache, state: state)
  }

  /// Each segment ends after a complete frame or image because Gemma 4 attends in both
  /// directions within one.
  private func segments(
    _ tokens: [Int], video: LMInput.ProcessedVideo, sizes: [THW], image: LMInput.ProcessedImage?
  ) throws -> [Segment] {
    let imageID = model.config.imageTokenId
    let media = [imageID, model.config.videoTokenId].compactMap(\.self)
    let ends = tokens.indices.filter { index in
      media.contains(tokens[index])
        && (index + 1 == tokens.count || tokens[index + 1] != tokens[index])
    }
    var result = [Segment]()
    var frame = 0
    var picture = 0
    var position = 0
    while position < ends.count {
      if tokens[ends[position]] == imageID {
        guard let image, let imageSizes = image.frames, picture < imageSizes.count else {
          throw VLMError.processing("Provide one image per placeholder.")
        }
        let pixels = image.pixels[picture..<(picture + 1)]
        result.append(
          Segment(
            end: ends[position] + 1, image: .init(pixels: pixels, frames: [imageSizes[picture]])))
        picture += 1
        position += 1
        continue
      }
      guard frame < sizes.count else {
        throw VLMError.processing("Provide one video frame per placeholder.")
      }
      let size = sizes[frame]
      var count = 1
      while count < Self.framesPerPass, frame + count < sizes.count, position + count < ends.count,
        tokens[ends[position + count]] != imageID, sizes[frame + count].h == size.h,
        sizes[frame + count].w == size.w
      {
        count += 1
      }
      let pixels = video.pixels[frame..<(frame + count), 0..., ..<size.h, ..<size.w]
      result.append(Segment(end: ends[position + count - 1] + 1, video: .init(pixels: pixels)))
      frame += count
      position += count
    }
    guard frame == sizes.count, picture == (image?.frames?.count ?? 0) else {
      throw VLMError.processing("Provide one placeholder per video frame and image.")
    }
    return result
  }
}
