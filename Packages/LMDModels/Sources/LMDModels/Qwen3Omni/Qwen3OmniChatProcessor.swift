//
//  Qwen3OmniChatProcessor.swift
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

struct Qwen3OmniChatProcessor: UserInputProcessor {
  let tokenizer: any Tokenizer
  let audioTokenID: Int
  let imageTokenID: Int
  let contextLimit: Int
  private let waveform: Qwen3OmniWaveformProcessor
  private let imageProcessor: Qwen3VLProcessor
  private let imageMerge: Int
  private let model: Qwen3OmniThinkerConfiguration
  private let frameVideo: Bool

  init(
    _ configuration: Qwen3OmniChatConfiguration,
    tokenizer: any Tokenizer,
    frameVideo: Bool
  ) throws {
    let settings = configuration.processor
    model = configuration.model
    try configuration.validate()
    guard
      let marker = tokenizer.convertIdToToken(model.audioTokenID),
      tokenizer.convertTokenToId(marker) == model.audioTokenID,
      tokenizer.encode(text: marker, addSpecialTokens: false) == [model.audioTokenID],
      model.audioTokenID != tokenizer.eosTokenId
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use the Qwen3 Omni Whisper audio processor and tokenizer."
      )
    }
    self.tokenizer = tokenizer
    self.frameVideo = frameVideo
    audioTokenID = model.audioTokenID
    imageTokenID = model.language.imageTokenId
    contextLimit = model.language.textConfiguration.maxPositionEmbeddings
    waveform = try Qwen3OmniWaveformProcessor(
      melBins: settings.featureSize,
      maximumSamples: settings.chunkLength * settings.samplingRate
    )
    let vision = model.language.visionConfiguration
    imageMerge = vision.spatialMergeSize

    var markers = [
      imageTokenID, model.language.visionStartTokenId, model.language.visionEndTokenId,
    ]
    if frameVideo {
      guard let rate = model.videoPositionsPerSecond, rate.isFinite, rate > 0 else {
        throw ModelFactoryError.invalidConfiguration("Provide the Qwen3 Omni video position rate.")
      }
      markers.append(model.language.videoTokenId)
    }
    guard let image = settings.imageProcessor,
      markers.allSatisfy({ id in
        guard let token = tokenizer.convertIdToToken(id) else { return false }
        return tokenizer.convertTokenToId(token) == id
          && tokenizer.encode(text: token, addSpecialTokens: false) == [id]
          && id != tokenizer.eosTokenId
      })
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Use the Qwen3 Omni still-image processor and tokenizer."
      )
    }
    imageProcessor = Qwen3VLProcessor(image, tokenizer: tokenizer)

  }

  private func tokenize(_ input: UserInput) throws -> [Int] {
    let videoToken = model.language.videoTokenId
    guard input.videos.isEmpty || (frameVideo && input.videos.count == 1 && input.images.isEmpty)
    else {
      throw VLMError.processing("Use the Qwen3 Omni Thinker processor for this media.")
    }
    let tokens: [Int]
    switch input.prompt {
    case .text(let text):
      tokens = tokenizer.encode(text: text, addSpecialTokens: false)
    case .messages(let messages):
      tokens = try tokenizer.applyChatTemplate(
        messages: messages,
        tools: input.tools,
        additionalContext: input.additionalContext
      )
    case .chat:
      tokens = try tokenizer.applyChatTemplate(
        messages: QwenAudioMessages().generate(from: input),
        tools: input.tools,
        additionalContext: input.additionalContext
      )
    }
    guard (1...contextLimit).contains(tokens.count),
      tokens.count(where: { $0 == audioTokenID }) == input.audios.count,
      tokens.count(where: { $0 == imageTokenID }) == input.images.count,
      tokens.count(where: { $0 == videoToken }) == input.videos.count
    else {
      throw VLMError.processing("Match each Qwen3 Omni media marker to an input within context.")
    }
    return tokens
  }

  func prepare(input: UserInput) async throws -> LMInput {
    let tokens = try tokenize(input)
    let videoToken = model.language.videoTokenId
    guard !input.audios.isEmpty || !input.images.isEmpty || !input.videos.isEmpty else {
      return LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
    }
    var features = [MLXArray]()
    var lengths = [Int]()
    var expanded = [Int]()
    var clip = 0
    var imagePieces = [MLXArray]()
    var imageGrids = [THW]()
    var video: Video?
    for token in tokens {
      if token == audioTokenID {
        let mel = try await audioFeatures(input.audios[clip])
        let frames = mel.dim(1)
        let placeholders = Qwen3OmniAudioEncoder.placeholderCount(forFrames: frames)
        guard placeholders <= contextLimit - expanded.count else {
          throw VLMError.processing("Shorten the Qwen3 Omni audio prompt.")
        }
        features.append(mel)
        lengths.append(frames)
        expanded.append(contentsOf: repeatElement(audioTokenID, count: placeholders))
        clip += 1
      } else if token == videoToken {
        let prepared = try preprocessVideo(
          input.videos[0],
          processing: input.processing,
          startIndex: expanded.count
        )
        video = prepared
        expanded.append(contentsOf: repeatElement(videoToken, count: prepared.span.count))
      } else if token == imageTokenID {
        let (patches, grid) = try preprocessImage(input, index: imageGrids.count)
        let count = grid.product / (imageMerge * imageMerge)
        guard grid.t == 1, count > 0, count <= contextLimit - expanded.count else {
          throw VLMError.processing("Shorten the Qwen3 Omni still-image prompt.")
        }
        imagePieces.append(patches)
        imageGrids.append(grid)
        expanded.append(contentsOf: repeatElement(imageTokenID, count: count))
      } else {
        guard expanded.count < contextLimit else {
          throw VLMError.processing("Shorten the Qwen3 Omni audio prompt.")
        }
        expanded.append(token)
      }
    }
    let text = LMInput.Text(tokens: MLXArray(expanded).expandedDimensions(axis: 0))
    let image: LMInput.ProcessedImage? =
      imagePieces.isEmpty
      ? nil : .init(pixels: concatenated(imagePieces), frames: imageGrids)
    let processedVideo = try processed(video, tokens: expanded)
    return LMInput(
      text: text,
      image: image,
      video: processedVideo,
      audio: Self.paddedAudio(features, lengths: lengths)
    )
  }

  private func preprocessImage(_ input: UserInput, index: Int) throws -> (MLXArray, THW) {
    try Task.checkCancellation()
    let image: CIImage
    do {
      image = try input.images[index].asCIImage()
    } catch {
      throw VLMError.processing("Provide a readable still image for Qwen3 Omni.")
    }
    return try imageProcessor.preprocess(images: [image], processing: input.processing)
  }

  private func audioFeatures(_ audio: UserInput.Audio) async throws -> MaterializedArray {
    try Task.checkCancellation()
    do {
      return try await waveform(audio)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw VLMError.processing("Provide readable waveform audio for Qwen3 Omni.")
    }
  }

  private struct Video {
    let pixels: MLXArray
    let grid: THW
    let span: Range<Int>
    let step: Float
  }

  private func processed(_ video: Video?, tokens expanded: [Int]) throws -> LMInput.ProcessedVideo?
  {
    let processedVideo: LMInput.ProcessedVideo?
    if let video {
      guard video.span.lowerBound > 0, video.span.upperBound < expanded.count,
        expanded[video.span.lowerBound - 1] == model.language.visionStartTokenId,
        expanded[video.span.upperBound] == model.language.visionEndTokenId
      else {
        throw VLMError.processing("Put the Qwen3 Omni video inside one vision delimiter pair.")
      }
      let axes = Qwen3OmniVideoPositions.axes(
        tokens: expanded.count,
        span: video.span,
        grid: video.grid,
        merge: imageMerge,
        temporalStep: video.step
      )
      let positions = MLXArray(axes.flatMap(\.self), [axes.count, 1, expanded.count])
      processedVideo = .init(pixels: video.pixels, positionIds: positions, frames: [video.grid])
    } else {
      processedVideo = nil
    }
    return processedVideo
  }

  private func preprocessVideo(
    _ video: UserInput.Video,
    processing: UserInput.Processing,
    startIndex: Int
  ) throws -> Video {
    let remaining = contextLimit - startIndex
    guard case .frames(let frames) = video.source, frames.count > 1,
      let rate = model.videoPositionsPerSecond
    else { throw VLMError.processing("Provide Qwen3 Omni video as sampled constant-rate frames.") }
    let start = frames[0].timeStamp.seconds
    let frameSeconds =
      (frames[frames.count - 1].timeStamp.seconds - start) / Double(frames.count - 1)
    let patchTime = model.language.visionConfiguration.temporalPatchSize
    let step = Float(frameSeconds * Double(patchTime)) * rate
    guard frameSeconds.isFinite, frameSeconds > 0, step.isFinite, step > 0,
      zip(frames, frames.dropFirst()).allSatisfy({ $1.timeStamp.seconds > $0.timeStamp.seconds })
    else { throw VLMError.processing("Use strictly increasing Qwen3 Omni video timestamps.") }

    let temporal = (frames.count - 1) / patchTime + 1
    guard temporal <= remaining, (step * Float(temporal)).isFinite else {
      throw VLMError.processing("Shorten the Qwen3 Omni video.")
    }
    // The decoder preserves source timestamps. Select the nearest frame at each uniform sample time.
    var source = 0
    let images = try frames.indices.map { index in
      try Task.checkCancellation()
      let time = start + Double(index) * frameSeconds
      while source + 1 < frames.count,
        abs(frames[source + 1].timeStamp.seconds - time)
          < abs(frames[source].timeStamp.seconds - time)
      {
        source += 1
      }
      let image = try frames[source].image.asCIImage()
      let supported = 1...Int(Int32.max)
      guard let width = Int(exactly: image.extent.width), supported.contains(width),
        let height = Int(exactly: image.extent.height), supported.contains(height)
      else { throw VLMError.processing("Check the Qwen3 Omni video frame dimensions.") }
      return image
    }
    let (pixels, grid) = try videoPatches(
      images, processing: processing, limit: remaining / temporal)
    let count = grid.t * (grid.h / imageMerge) * (grid.w / imageMerge)
    return Video(pixels: pixels, grid: grid, span: startIndex..<(startIndex + count), step: step)
  }

  private func videoPatches(_ images: [CIImage], processing: UserInput.Processing, limit: Int)
    throws -> (MLXArray, THW)
  {
    let processed = images.map { MediaProcessing.apply($0, processing: processing) }
    let size = try imageProcessor.imageTargetSize(processed, processing: processing)
    let factor = imageProcessor.config.patchSize * imageProcessor.config.mergeSize
    let rows = Int(size.height) / factor
    let columns = Int(size.width) / factor
    guard rows > 0, columns > 0, rows <= limit / columns else {
      throw VLMError.processing("Reduce the video duration or frame dimensions.")
    }
    return try imageProcessor.imagePatches(processed, targetSize: size)
  }

  private static func paddedAudio(_ features: [MLXArray], lengths: [Int]) -> LMInput.ProcessedAudio?
  {
    guard let width = lengths.max() else { return nil }
    let batch = stacked(
      zip(features, lengths).map { mel, count in
        padded(mel, widths: [0, [0, width - count]])
      }
    )
    let mask =
      MLXArray.arange(width).expandedDimensions(axis: 0)
      .< MLXArray(lengths).expandedDimensions(axis: 1)
    return .init(features: batch, mask: mask.asType(.int32))
  }
}
