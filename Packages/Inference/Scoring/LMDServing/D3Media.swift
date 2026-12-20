//
//  D3Media.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct D3Media {
  private static let minimumPixels = 65_536
  private static let maximumPixels = 1_638_400
  private static let delimiterCount = 2

  private let images: DecisionImages
  private let video: D3Video
  private let videoTokens: [[Int]]
  private let imageID: Int
  private let videoID: Int
  private let limit: Int

  init(
    images urls: [String],
    videos: [String],
    context: ModelContext,
    config: Qwen35Configuration,
    limit: Int
  ) async throws {
    self.limit = limit
    imageID = config.imageTokenId
    videoID = config.videoTokenId
    do {
      images = try DecisionImages(
        urls,
        context: context,
        limit: limit,
        processing: .init(minPixels: Self.minimumPixels, maxPixels: Self.maximumPixels))
      video = try await D3Video(
        videos, context: context, limit: limit - images.counts.reduce(0, +))
    } catch is DecisionImages.ContextLimit {
      throw DecisionScorer.D3ContextLimit()
    }
    guard !urls.isEmpty || !videos.isEmpty else {
      videoTokens = []
      return
    }

    let tokenizer = context.tokenizer
    let markers = [
      ("<|image_pad|>", config.imageTokenId), ("<|video_pad|>", config.videoTokenId),
      ("<|vision_start|>", config.visionStartTokenId), ("<|vision_end|>", config.visionEndTokenId),
    ]
    guard config.imageTokenIndex == imageID, config.videoTokenIndex == videoID,
      Set(markers.map(\.1)).count == markers.count,
      markers.allSatisfy({ text, id in
        (0..<config.textConfiguration.vocabularySize).contains(id)
          && tokenizer.encode(text: text, addSpecialTokens: false) == [id]
      })
    else {
      throw ScoringError("model", "The D3 media markers do not match the tokenizer.")
    }

    var replacements: [[Int]] = []
    var remaining = limit - images.counts.reduce(0, +)
    for clip in video.clips {
      var ids: [Int] = []
      for segment in clip {
        try Task.checkCancellation()
        let timestamp = String(
          format: "<%.1f seconds>", locale: Locale(identifier: "en_US_POSIX"), segment.time)
        let timeIDs = tokenizer.encode(text: timestamp, addSpecialTokens: false)
        guard !timeIDs.isEmpty, !timeIDs.contains(imageID), !timeIDs.contains(videoID) else {
          throw ScoringError("model", "The tokenizer cannot encode the D3 video timestamp.")
        }
        let length = timeIDs.count + Self.delimiterCount + segment.count
        guard length <= remaining else { throw DecisionScorer.D3ContextLimit() }
        remaining -= length
        ids.append(contentsOf: timeIDs)
        ids.append(config.visionStartTokenId)
        ids.append(contentsOf: repeatElement(videoID, count: segment.count))
        ids.append(config.visionEndTokenId)
      }
      replacements.append(ids)
    }
    videoTokens = replacements
  }

  func prompt(system: String, text: String, tokenizer: any Tokenizer) throws -> [Int] {
    let hasMedia = !images.counts.isEmpty || !videoTokens.isEmpty
    var user: MLXLMCommon.Message = ["role": "user", "content": text]
    if hasMedia {
      var parts = images.counts.map { _ in ["type": "image"] }
      parts += videoTokens.map { _ in ["type": "video"] }
      parts.append(["type": "text", "text": text])
      user["content"] = parts
    }
    let ids = try tokenizer.applyChatTemplate(
      messages: [["role": "system", "content": system], user],
      tools: nil,
      additionalContext: ["enable_thinking": false])
    guard hasMedia else { return ids }
    let expected =
      Array(repeating: imageID, count: images.counts.count)
      + Array(repeating: videoID, count: videoTokens.count)
    guard ids.filter({ $0 == imageID || $0 == videoID }) == expected else {
      throw ScoringError("state", "Use one placeholder per image or video, in input order.")
    }
    let visual = images.counts.reduce(0, +) + videoTokens.reduce(0) { $0 + $1.count }
    guard ids.count - expected.count <= limit - visual else {
      throw DecisionScorer.D3ContextLimit()
    }
    let expanded = try images.expand(ids, imageTokenID: imageID, limit: limit)
    guard !videoTokens.isEmpty else { return expanded }
    var tokens: [Int] = []
    var clip = 0
    for id in expanded {
      if id == videoID {
        tokens.append(contentsOf: videoTokens[clip])
        clip += 1
      } else {
        tokens.append(id)
      }
    }
    return tokens
  }

  func input(_ tokens: [Int]) -> LMInput {
    LMInput(text: .init(tokens: MLXArray(tokens)), image: images.processed, video: video.processed)
  }
}
