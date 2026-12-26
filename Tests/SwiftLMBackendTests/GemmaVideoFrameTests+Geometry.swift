//
//  GemmaVideoFrameTests+Geometry.swift
//  SwiftLMBackendTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Nimble
import XCTest

@testable import SwiftLMBackend

private let log = AppLogger.logger(category: "GemmaVideoGeometryTests")

extension GemmaVideoFrameTests {
  private enum Frame {
    static let squareSide = 384
    static let longEdge = 1_920
    static let shortEdge = 1_080
    static let resizedLongEdge = 528
    static let resizedShortEdge = 288
    static let squareTokens = 64
    static let rectangleTokens = 66
    static let channels = 3
    static let square = CGSize(width: squareSide, height: squareSide)
    static let landscape = CGSize(width: longEdge, height: shortEdge)
    static let portrait = CGSize(width: shortEdge, height: longEdge)
  }

  private static let vocabulary = 262_144
  private static let standardProcessor = """
    {"processor_class":"Gemma4Processor",
     "image_processor":{"do_normalize":false,"image_mean":[0,0,0],"image_std":[1,1,1],
       "max_soft_tokens":280,"patch_size":16,"pooling_kernel_size":3},
     "video_processor":{"do_normalize":true,"image_mean":[0,0,0],"image_std":[1,1,1],
       "max_soft_tokens":70,"patch_size":16,"pooling_kernel_size":3,"num_frames":32}}
    """

  func testSquareFrameUsesAllVideoFeatures() async throws {
    try await verifyFrame(
      size: Frame.square,
      height: Frame.squareSide,
      width: Frame.squareSide,
      tokens: Frame.squareTokens
    )
  }

  func testLandscapeFrameUsesAllVideoFeatures() async throws {
    try await verifyFrame(
      size: Frame.landscape,
      height: Frame.resizedShortEdge,
      width: Frame.resizedLongEdge,
      tokens: Frame.rectangleTokens
    )
  }

  func testMixedFrameSizesPreserveOrderAndExcludePaddingFromLogits() async throws {
    let input = try await videoInput(
      sizes: [Frame.square, Frame.landscape, Frame.portrait],
      tokenCounts: [Frame.squareTokens, Frame.rectangleTokens, Frame.rectangleTokens]
    )
    let video = try XCTUnwrap(input.video)
    let frames = try XCTUnwrap(video.frames)
    let side = Frame.resizedLongEdge
    let frameCount = 3
    expect(video.pixels.shape) == [frameCount, Frame.channels, side, side]
    expect(frames.map(\.h)) == [Frame.squareSide, Frame.resizedShortEdge, side]
    expect(frames.map(\.w)) == [Frame.squareSide, side, Frame.resizedShortEdge]

    let changed = frames.enumerated().map { index, frame in
      padded(
        video.pixels[index..<(index + 1), 0..., ..<frame.h, ..<frame.w],
        widths: [0, 0, .init((0, side - frame.h)), .init((0, side - frame.w))],
        value: MLXArray(1)
      )
    }
    let pixels = concatenated(changed)
    expect(arrayEqual(video.pixels, pixels).item(Bool.self)) == false
    let model = try makeModel()
    let original = try logits(model: model, input: input)
    let paddedInput = LMInput(text: input.text, video: .init(pixels: pixels, frames: frames))
    let result = try logits(model: model, input: paddedInput)
    expect(allClose(original, result, rtol: 0, atol: 0).item(Bool.self)) == true
  }

  func testGroupedFramesAndImageMatchSinglePass() async throws {
    let frameCount = 5
    let clip = try await videoInput(
      sizes: Array(repeating: Frame.square, count: frameCount),
      tokenCounts: Array(repeating: Frame.squareTokens, count: frameCount)
    )
    let video = try XCTUnwrap(clip.video)
    let imageToken = 258_880
    let picture = Array(repeating: imageToken, count: Frame.squareTokens)
    let clipTokens = clip.text.tokens.asArray(Int.self)
    let separator = Array(clipTokens.suffix(1))
    let tokens = separator + picture + clipTokens + picture + separator
    let side = Frame.squareSide
    let input = LMInput(
      text: .init(tokens: MLXArray(tokens, [1, tokens.count])),
      image: .init(
        pixels: concatenated([video.pixels[..<1], 1 - video.pixels[..<1]]),
        frames: [THW(1, side, side), THW(1, side, side)]
      ),
      video: video
    )
    let model = try makeModel()
    model.apply { $0.asType(.float32) }
    // The M5 GPU rounds float32 products differently for each batch shape.
    try Device.withDefaultDevice(.cpu) {
      let expected = try logits(target: model, input: input)
      let actual = try logits(model: model, input: input)
      let tolerance: Double = 1e-3
      expect(allClose(actual, expected, rtol: tolerance, atol: tolerance).item(Bool.self)) == true
    }
  }

  func testLegacyVideoSequenceLengthPreservesFortyFramesThroughInference() async throws {
    let legacy = """
      {"processor_class":"Gemma4Processor","patch_size":2,"pooling_kernel_size":1,
       "video_seq_length":4,"video_max_frames":2}
      """
    let frameCount = 40
    let side = 4
    let tokenCount = 4
    let patchSize = 2
    let input = try await videoInput(
      sizes: Array(repeating: CGSize(width: side, height: side), count: frameCount),
      tokenCounts: Array(repeating: tokenCount, count: frameCount),
      configuration: legacy
    )
    try assertVideoPixels(input, frameCount: frameCount)
    let model = try makeModel(patchSize: patchSize, poolingKernelSize: 1)
    let output = try logits(model: model, input: input)
    expect(output.shape) == [1, 1, Self.vocabulary]
    expect(isFinite(output).all().item(Bool.self)) == true
  }

  private func verifyFrame(size: CGSize, height: Int, width: Int, tokens: Int) async throws {
    let input = try await videoInput(sizes: [size], tokenCounts: [tokens])
    let video = try XCTUnwrap(input.video)
    let frames = try XCTUnwrap(video.frames)
    expect(video.pixels.shape) == [1, Frame.channels, height, width]
    expect(frames.map(\.h)) == [height]
    expect(frames.map(\.w)) == [width]
    let model = try makeModel()
    let original = try logits(model: model, input: input)
    let blank = LMInput(
      text: input.text,
      video: .init(pixels: MLXArray.zeros(like: video.pixels), frames: frames)
    )
    let changed = try logits(model: model, input: blank)
    expect(original.shape) == [1, 1, Self.vocabulary]
    expect(isFinite(original).all().item(Bool.self)) == true
    let tolerance: Double = 1e-5
    expect(allClose(original, changed, rtol: tolerance, atol: tolerance).item(Bool.self)) == false
  }

  private func videoInput(
    sizes: [CGSize],
    tokenCounts: [Int],
    configuration: String = GemmaVideoFrameTests.standardProcessor
  ) async throws -> LMInput {
    let directory = try makeModernTokenizerFixture()
    let (processor, tokenizer) = try await makeProcessor(
      directory: directory,
      configuration: Data(configuration.utf8)
    )
    let framesPerSecond = 16
    let frameDurationMicroseconds = 62_500
    let videoToken = 258_884
    let startToken = 255_999
    let endToken = 258_882
    let frames = sizes.enumerated().map { index, size in
      let color = CIColor(red: index == 0 ? 1 : 0, green: index == 1 ? 1 : 0, blue: 1)
      let image = CIImage(color: color).cropped(to: CGRect(origin: .zero, size: size))
      return UserInput.VideoFrame(
        image: .ciImage(image),
        timeStamp: CMTime(value: Int64(index), timescale: CMTimeScale(framesPerSecond))
      )
    }
    let request = UserInput(chat: [.user("Describe the clip.", videos: [.frames(frames)])])
    let input = try await processor.prepare(input: request)
    let tokens = input.text.tokens.asArray(Int.self)
    expect(tokens.count { $0 == videoToken }) == tokenCounts.reduce(0, +)
    expect(tokens.count { $0 == startToken }) == sizes.count
    expect(tokens.count { $0 == endToken }) == sizes.count
    let blocks = tokenCounts.enumerated().map { index, count in
      let timestamp = String(
        format: "00:%02d.%06d",
        index / framesPerSecond,
        index % framesPerSecond * frameDurationMicroseconds
      )
      return timestamp + " <|image>" + String(repeating: "<|video|>", count: count) + "<image|>"
    }
    let decoded = tokenizer.decode(tokenIds: tokens, skipSpecialTokens: false)
    expect(decoded) == blocks.joined(separator: " ") + " Describe the clip."
    return input
  }

  private func logits(model: Gemma4, input: LMInput) throws -> MLXArray {
    try logits(target: Gemma4VideoPrompt(model), input: input)
  }

  private func logits(target: any LanguageModel, input: LMInput) throws -> MLXArray {
    let result = try target.prepare(
      input,
      cache: target.newCache(parameters: nil),
      state: nil,
      prefill: .init(chunking: .unchunked)
    )
    guard case .logits(let output) = result else {
      throw VLMError.processing("Gemma 4 did not produce logits for the video prompt.")
    }
    let last = output.logits[0..., (-1)..., 0...]
    eval(last)
    return last
  }

  private func makeModel(patchSize: Int = 16, poolingKernelSize: Int = 3) throws -> Gemma4 {
    let metadata = """
      {
        "model_type":"gemma4","video_token_id":258884,
        "text_config":{
          "hidden_size":8,"num_hidden_layers":1,"intermediate_size":16,
          "num_attention_heads":1,"num_key_value_heads":1,
          "head_dim":8,"global_head_dim":8,"vocab_size":262144,
          "hidden_size_per_layer_input":0,"num_kv_shared_layers":0,
          "sliding_window":512,"sliding_window_pattern":2,
          "max_position_embeddings":512,"use_double_wide_mlp":false,
          "tie_word_embeddings":true
        },
        "vision_config":{
          "num_hidden_layers":1,"hidden_size":8,"intermediate_size":16,
          "num_attention_heads":1,"head_dim":8,
          "patch_size":\(patchSize),"pooling_kernel_size":\(poolingKernelSize),
          "position_embedding_size":64
        }
      }
      """
    let configuration = try JSONDecoder().decode(
      Gemma4Configuration.self,
      from: Data(metadata.utf8)
    )
    let seed: UInt64 = 71
    let model = withRandomState(.init(seed: seed)) { Gemma4(configuration) }
    model.apply { $0.asType(.float16) }
    eval(model)
    log.debug("video.model_created patch_size=\(patchSize, privacy: .public)")
    return model
  }
}
