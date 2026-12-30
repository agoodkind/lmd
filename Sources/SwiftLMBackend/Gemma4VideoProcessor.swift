//
//  Gemma4VideoProcessor.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct Gemma4VideoProcessor: UserInputProcessor {
  private struct Configuration: Decodable {
    let settings: Gemma4ProcessorConfiguration
    let budget: Int

    enum CodingKeys: String, CodingKey {
      case videoSoftTokensPerFrame = "video_soft_tokens_per_frame"
      case videoSequenceLength = "video_seq_length"
    }

    init(from decoder: Decoder) throws {
      settings = try Gemma4ProcessorConfiguration(from: decoder)
      let values = try decoder.container(keyedBy: CodingKeys.self)
      budget =
        try values.decodeIfPresent(Int.self, forKey: .videoSoftTokensPerFrame)
        ?? values.decodeIfPresent(Int.self, forKey: .videoSequenceLength)
        ?? settings.videoSoftTokensPerFrame
      guard budget > 0 else {
        throw VLMError.processing("Use a positive video token budget.")
      }
    }
  }

  private let config: Gemma4ProcessorConfiguration
  private let budget: Int
  private let tokenizer: any Tokenizer

  init(configuration: Data, tokenizer: any Tokenizer) throws {
    let video = try JSONDecoder.json5().decode(Configuration.self, from: configuration)
    self.config = video.settings
    self.budget = video.budget
    self.tokenizer = tokenizer
  }

  func prepare(input: UserInput) async throws -> LMInput {
    let processor = Gemma4Processor(config, tokenizer: tokenizer)
    guard !input.videos.isEmpty, let marker = config.videoTokenId else {
      return try await processor.prepare(input: input)
    }
    let prepared = try await processor.prepare(input: prompt(input))
    let space = tokenizer.encode(text: " ", addSpecialTokens: false)
    var videos = input.videos.makeIterator()
    var frames = [MLXArray]()
    var geometry = [THW]()
    let heightAxis = 2
    let widthAxis = 3
    var tokens = [Int]()
    for token in prepared.text.tokens.asArray(Int.self) {
      guard token == marker else {
        tokens.append(token)
        continue
      }
      guard let video = videos.next() else {
        throw VLMError.processing("Provide one video per placeholder.")
      }
      let sampled = try await sample(video, processing: input.processing)
      for (pixels, time) in zip(sampled.pixels, sampled.timestamps) {
        let size = THW(1, pixels.dim(heightAxis), pixels.dim(widthAxis))
        frames.append(pixels)
        geometry.append(size)
        tokens.append(contentsOf: try timestampTokens(time))
        tokens.append(config.boiTokenId)
        let count = config.softTokenCount(height: size.h, width: size.w)
        tokens.append(contentsOf: repeatElement(marker, count: count))
        if let end = config.eoiTokenId { tokens.append(end) }
        tokens.append(contentsOf: space)
      }
    }
    guard videos.next() == nil else {
      throw VLMError.processing("Provide one placeholder per video.")
    }
    return LMInput(
      text: .init(tokens: MLXArray(tokens).expandedDimensions(axis: 0)),
      image: prepared.image,
      video: try paddedVideo(frames, geometry: geometry)
    )
  }

  private func prompt(_ input: UserInput) -> UserInput {
    var request = input
    if case .chat(var messages) = input.prompt {
      for index in messages.indices where !messages[index].videos.isEmpty {
        let count = messages[index].videos.count
        // Gemma's chat template reads the video markers as text.
        if messages[index].role != .system {
          messages[index].content =
            String(repeating: "<|video|>", count: count) + messages[index].content
          for image in messages[index].images.indices {
            messages[index].images[image].label = nil
          }
        }
        messages[index].videos = []
      }
      request.prompt = .chat(messages)
    }
    request.videos = []
    return request
  }

  private func sample(_ video: UserInput.Video, processing: UserInput.Processing) async throws
    -> (pixels: [MLXArray], timestamps: [Double])
  {
    // LMD already applied the request's frame limit to decoded frames.
    let limit: Int
    if case .frames = video.source {
      limit = .max
    } else {
      limit = config.videoMaxFrames
    }
    return try await VisionFrames.sample(
      video,
      processing: processing.video,
      defaultFPS: 1,
      count: (limit, "Video input must contain at least one frame.")
    ) { image, _ in
      let size = config.aspectPreservingTargetSize(for: image.extent.size, budget: budget)
      var options = processing
      options.resize = size
      var result = MediaProcessing.inSRGBToneCurveSpace(
        MediaProcessing.apply(image, processing: options)
      )
      if result.extent.size != size {
        result = MediaProcessing.resampleBicubic(result, to: size)
      }
      guard config.doNormalize else { return result }
      return MediaProcessing.normalize(
        result,
        mean: config.imageMeanTuple,
        std: config.imageStdTuple
      )
    }
  }

  private func paddedVideo(_ pixels: [MLXArray], geometry: [THW]) throws -> LMInput.ProcessedVideo {
    guard let height = geometry.map(\.h).max(), let width = geometry.map(\.w).max() else {
      throw VLMError.processing("Supply at least one video frame.")
    }
    let frames = zip(pixels, geometry).map { frame, size in
      guard size.h != height || size.w != width else { return frame }
      return MLX.padded(
        frame,
        widths: [0, 0, .init((0, height - size.h)), .init((0, width - size.w))]
      )
    }
    return LMInput.ProcessedVideo(pixels: concatenated(frames), frames: geometry)
  }

  private func timestampTokens(_ seconds: Double) throws -> [Int] {
    let microsPerSecond: Int64 = 1_000_000
    let secondsPerMinute: Int64 = 60
    guard seconds >= 0, let total = Int64(exactly: (seconds * Double(microsPerSecond)).rounded())
    else {
      throw VLMError.processing("Video frames must use finite, nonnegative timestamps.")
    }
    let wholeSeconds = total / microsPerSecond
    let timestamp = String(
      format: "%02lld:%02lld.%06lld ",
      locale: Locale(identifier: "en_US_POSIX"),
      wholeSeconds / secondsPerMinute,
      wholeSeconds % secondsPerMinute,
      total % microsPerSecond
    )
    return tokenizer.encode(text: timestamp, addSpecialTokens: false)
  }
}
