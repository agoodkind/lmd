//
//  Qwen4VLProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct Qwen4VLProcessor: UserInputProcessor {
  let settings: Qwen3VLProcessorConfiguration
  let declaredType: String?
  let tokenizer: any Tokenizer

  init(
    _ config: Qwen3VLProcessorConfiguration, tokenizer: any Tokenizer, declaredType: String? = nil
  ) {
    settings = config
    self.tokenizer = tokenizer
    self.declaredType = declaredType
  }

  func prepare(input: UserInput) async throws -> LMInput {
    let processor = Qwen3VLProcessor(settings, tokenizer: tokenizer)
    // The chat messages retain their video markers. Qwen3 prepares the text and images.
    var prompt = input
    prompt.videos = []
    let prepared = try await processor.prepare(input: prompt)
    guard !input.videos.isEmpty else { return prepared }

    var pixels = [MLXArray]()
    var grids = [THW]()
    var timestamps = [[Double]]()
    let framesPerSecond = 2.0
    for video in input.videos {
      var size = CGSize.zero
      let frames = try await VisionFrames.sample(
        video,
        processing: input.processing.video,
        defaultFPS: framesPerSecond,
        count: (.max, "Qwen4 requires at least one video frame.")
      ) { frame, _ in
        let image = MediaProcessing.apply(frame, processing: input.processing)
        if size == .zero {
          size = try processor.imageTargetSize([image], processing: input.processing)
        }
        return VisionFrames.normalized(
          image, size: size, mean: settings.imageMean, std: settings.imageStd)
      }
      let (values, grid) = try QwenVL.patchify(
        images: frames.pixels,
        mergeSize: settings.mergeSize,
        patchSize: settings.patchSize,
        temporalPatchSize: settings.temporalPatchSize)
      pixels.append(values)
      grids.append(grid)
      timestamps.append(frames.timestamps)
    }
    let tokens = try expandVideos(
      tokens: prepared.text.tokens.asArray(Int.self), grids: grids, timestamps: timestamps)
    // Each timestamp introduces a separate video marker with one temporal grid.
    let slices = grids.flatMap { Array(repeating: THW(1, $0.h, $0.w), count: $0.t) }
    return LMInput(
      text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)),
      image: prepared.image,
      video: .init(pixels: concatenated(pixels), frames: slices))
  }

  private func expandVideos(tokens: [Int], grids: [THW], timestamps: [[Double]]) throws -> [Int] {
    guard let start = tokenizer.convertTokenToId("<|vision_start|>"),
      let end = tokenizer.convertTokenToId("<|vision_end|>"),
      let pad = tokenizer.convertTokenToId("<|video_pad|>")
    else {
      throw VLMError.processing(
        "Qwen4 requires the vision delimiters and video padding token.")
    }
    let ranges = tokens.ranges(of: [start, pad, end])
    guard ranges.count == grids.count, grids.count == timestamps.count else {
      throw VLMError.processing(
        "Qwen4 needs one placeholder and one set of timestamps per video.")
    }
    var result = [Int]()
    var cursor = 0
    for (index, range) in ranges.enumerated() {
      result.append(contentsOf: tokens[cursor..<range.lowerBound])
      let grid = grids[index]
      let times = timestamps[index]
      let stride = settings.temporalPatchSize
      guard stride > 0, !times.isEmpty, (times.count - 1) / stride + 1 == grid.t else {
        throw VLMError.processing("Qwen4 video timestamps do not match the temporal grid.")
      }
      let count = grid.h * grid.w / (settings.mergeSize * settings.mergeSize)
      let endpoints = 2.0
      for frame in 0..<grid.t {
        let first = frame * stride
        let last = min(first + stride, times.count) - 1
        let midpoint = (times[first] + times[last]) / endpoints
        let stamp = String(
          format: "<%.1f seconds>", locale: Locale(identifier: "en_US_POSIX"), midpoint)
        result.append(contentsOf: tokenizer.encode(text: stamp, addSpecialTokens: false))
        result.append(start)
        result.append(contentsOf: repeatElement(pad, count: count))
        result.append(end)
      }
      cursor = range.upperBound
    }
    result.append(contentsOf: tokens[cursor...])
    return result
  }
}
