//
//  GLM5NextProcessor.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

struct GLM5MediaSettings: Decodable, Sendable, Equatable {
  let patch: Int
  let temporal: Int
  let merge: Int
  let expand: Int
  let mean: [CGFloat]
  let std: [CGFloat]
  let minTokens: Int
  let maxTokens: Int
  let rescale: Bool
  let normalize: Bool
  let convertRGB: Bool
  let resize: Bool
  let scale: Double
  let resample: Int

  enum CodingKeys: String, CodingKey {
    case patch = "patch_size"
    case temporal = "temporal_patch_size"
    case merge = "merge_size"
    case expand = "patch_expand_factor"
    case mean = "image_mean"
    case std = "image_std"
    case minTokens = "min_image_tokens"
    case maxTokens = "max_image_tokens"
    case rescale = "do_rescale"
    case normalize = "do_normalize"
    case convertRGB = "do_convert_rgb"
    case resize = "do_resize"
    case scale = "rescale_factor"
    case resample
  }

  func validate(maximum: Int) throws {
    let grid = GLM5ImageGrid.self
    let bicubic = 3
    let rescaleTolerance = 1e-8
    guard (1...grid.maxPatch).contains(patch), temporal == grid.temporal, merge == grid.merge,
      expand == 1,
      mean.count == grid.channels, std.count == grid.channels, mean.allSatisfy(\.isFinite),
      std.allSatisfy({ $0.isFinite && $0 > 0 }), minTokens > 0,
      maxTokens >= minTokens, maxTokens <= maximum, rescale, normalize,
      convertRGB, resize, abs(scale - 1 / Double(UInt8.max)) < rescaleTolerance, resample == bicubic
    else { throw VLMError.processing("Check GLM-5 Next pixel and patch settings.") }
  }

  // The canvas aligns to a complete merged patch. Resize the content without stretching it.
  func canvas(_ size: CGSize, frames: Int, processing: UserInput.Processing) throws -> CGSize {
    let factor = patch * merge
    let sizeLimit = 1_000_000
    let halves = 2
    let pairs = (frames + 1) / temporal
    guard frames > 0, let height = Int(exactly: size.height.rounded()),
      let width = Int(exactly: size.width.rounded()),
      (1...sizeLimit).contains(height), (1...sizeLimit).contains(width)
    else { throw VLMError.processing("Use a nonempty GLM-5 Next media grid.") }
    let pixels = factor * factor
    let minimum = max(minTokens * pixels, processing.minPixels ?? 0)
    let maximum = min(maxTokens * pixels, processing.maxPixels ?? maxTokens * pixels)
    guard minimum <= maximum, maximum / pairs >= pixels else {
      throw VLMError.processing(
        "The GLM-5 Next media budget cannot fit the requested frames.")
    }
    func align(_ length: Int) -> Int { ((length + factor - 1) / factor) * factor }
    var rows = align(height)
    var cols = align(width)
    if rows * cols * pairs < minimum {
      let scaleUp = sqrt(Double(minimum) / Double(height * width * pairs))
      rows = align(Int(ceil(Double(height) * scaleUp)))
      cols = align(Int(ceil(Double(width) * scaleUp)))
    }
    if rows * cols * pairs > maximum {
      var low = 1
      var high = height
      rows = factor
      cols = factor
      while low <= high {
        let mid = (low + high) / halves
        let candidate = align(max(1, width * mid / height))
        if align(mid) * candidate * pairs <= maximum {
          rows = align(mid)
          cols = candidate
          low = mid + 1
        } else {
          high = mid - 1
        }
      }
    }
    return CGSize(width: cols, height: rows)
  }

  func render(_ image: CIImage, canvas: CGSize, frames: Int) -> CIImage {
    let size = image.extent.size
    let minimum = minTokens * patch * patch * merge * merge
    var ratio = min(canvas.width / size.width, canvas.height / size.height)
    if size.width * size.height * CGFloat((frames + 1) / temporal) >= CGFloat(minimum) {
      ratio = min(1, ratio)
    }
    let content = CGSize(
      width: max(1, floor(size.width * ratio)), height: max(1, floor(size.height * ratio)))
    let source = image.transformed(
      by: .init(translationX: -image.extent.minX, y: -image.extent.minY))
    let resized = MediaProcessing.resampleBicubic(source.toSRGB(), to: content)
    let background = CIImage(color: .black).cropped(to: CGRect(origin: .zero, size: canvas))
    let placed = resized.transformed(
      by: .init(translationX: 0, y: canvas.height - content.height))
    let blue = GLM5ImageGrid.channels - 1
    return placed.composited(over: background).normalized(
      mean: (mean[0], mean[1], mean[blue]), std: (std[0], std[1], std[blue]))
  }

  func pack(_ frames: [MLXArray]) throws -> (MLXArray, THW) {
    try QwenVL.patchify(
      images: frames, mergeSize: merge, patchSize: patch, temporalPatchSize: temporal)
  }
}

// MARK: - GLM5NextImageConfiguration

public struct GLM5NextImageConfiguration: Decodable, Sendable {
  let settings: GLM5MediaSettings
  public var maxImageTokens: Int { settings.maxTokens }
  public var minImageTokens: Int { settings.minTokens }

  private enum CodingKeys: String, CodingKey {
    case type = "image_processor_type"
    case processor = "processor_class"
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    guard try fields.decode(String.self, forKey: .type) == "Glm5NextImageProcessor",
      try fields.decode(String.self, forKey: .processor) == "Glm5NextProcessor"
    else { throw VLMError.processing("Select Glm5NextProcessor and Glm5NextImageProcessor.") }
    settings = try GLM5MediaSettings(from: decoder)
    let maxTokens = 8_000
    try settings.validate(maximum: maxTokens)
  }

  func validate(_ vision: GlmOcrConfiguration.VisionConfiguration) throws {
    guard settings.patch == vision.patchSize, settings.merge == vision.spatialMergeSize,
      settings.temporal == vision.temporalPatchSize
    else {
      throw VLMError.processing("Match the image processor to the GLM-5 Next vision tower.")
    }
  }
}

// MARK: - GLM5NextVideoConfiguration

public struct GLM5NextVideoConfiguration: Decodable, Sendable {
  let settings: GLM5MediaSettings
  public var maxImageTokens: Int { settings.maxTokens }
  public var minImageTokens: Int { settings.minTokens }
  public let fps: Double
  public let maxFrames: Int

  private enum CodingKeys: String, CodingKey {
    case type = "video_processor_type"
    case sample = "do_sample_frames"
    case fps
    case maxFrames = "max_frames"
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    settings = try GLM5MediaSettings(from: decoder)
    fps = try fields.decode(Double.self, forKey: .fps)
    maxFrames = try fields.decode(Int.self, forKey: .maxFrames)
    let maximumFrames = 2_048
    let maximumTokens = 240_000
    guard try fields.decode(String.self, forKey: .type) == "Glm5NextVideoProcessor",
      try fields.decode(Bool.self, forKey: .sample), fps.isFinite, fps > 0,
      (1...maximumFrames).contains(maxFrames)
    else { throw VLMError.processing("Check GLM-5 Next video frame sampling.") }
    try settings.validate(maximum: maximumTokens)
  }

  func validate(_ image: GLM5NextImageConfiguration) throws {
    guard settings.patch == image.settings.patch, settings.mean == image.settings.mean,
      settings.std == image.settings.std
    else {
      throw VLMError.processing(
        "Match GLM-5 Next video patches and color settings to the image processor.")
    }
  }
}

// MARK: - GLM5NextProcessor

struct GLM5NextProcessor: UserInputProcessor {
  let image: GLM5NextImageConfiguration
  let tokenizer: any Tokenizer
  private var model: GLM5NextVisionConfiguration?
  private var video: Result<GLM5NextVideoConfiguration, VLMError> =
    .failure(.processing("Supply a matching GLM-5 Next video_preprocessor_config.json."))

  init(_ config: GLM5NextImageConfiguration, tokenizer: any Tokenizer) {
    image = config
    self.tokenizer = tokenizer
  }

  mutating func configure(_ config: GLM5NextVisionConfiguration, videoURL: URL) throws {
    try image.validate(config.vision)
    model = config
    if FileManager.default.fileExists(atPath: videoURL.path) {
      video = Result {
        let settings = try JSONDecoder.json5().decode(
          GLM5NextVideoConfiguration.self, from: Data(contentsOf: videoURL))
        try settings.validate(image)
        return settings
      }.mapError { error in
        VLMError.processing("Check video_preprocessor_config.json. \(error)")
      }
    }
  }

  private func render(_ input: UserInput, model: GLM5NextVisionConfiguration) throws -> [Int] {
    let messages = Qwen3VLMessageGenerator().generate(
      from: input.removingSpecialTokenLabels(using: tokenizer))
    func text(_ raw: String) throws -> String {
      guard !model.markers.keys.contains(where: { raw.contains($0) }) else {
        throw VLMError.processing(
          "Attach GLM-5 Next media instead of writing marker tokens.")
      }
      return raw
    }
    let rendered = try messages.map { message -> MLXLMCommon.Message in
      var result = message
      if let content = message["content"] as? String {
        result["content"] = try text(content)
      } else if let parts = message["content"] as? [[String: String]] {
        // The published template substitutes an inability reminder for media dictionaries.
        let fragments = try parts.map { part -> String in
          switch part["type"] {
          case "image": return "<|begin_of_image|><|image|><|end_of_image|>"
          case "video": return "<|begin_of_video|><|video|><|end_of_video|>"
          case "text":
            guard let value = part["text"] else {
              throw VLMError.processing("Provide text content.")
            }
            return try text(value)
          default: throw VLMError.processing("Use text, images or video with GLM-5 Next.")
          }
        }
        result["content"] = fragments.joined()
      } else {
        throw VLMError.processing("Check the GLM-5 Next message content.")
      }
      return result
    }
    return try tokenizer.applyChatTemplate(
      messages: rendered, tools: input.tools, additionalContext: input.additionalContext)
  }

  private struct Clip {
    let pixels: MLXArray
    let grid: THW
    let times: [Double]
  }

  private func frames(
    _ source: UserInput.Video, processing: UserInput.Processing
  ) async throws -> Clip {
    let settings = try video.get()
    let spec = settings.settings
    let arrays: [MLXArray]
    let times: [Double]
    if case .frames(let frames) = source.source {
      guard let first = frames.first, frames.count <= settings.maxFrames else {
        throw VLMError.processing("Check the GLM-5 Next video frame count.")
      }
      let original = try MediaProcessing.apply(
        first.image.asCIImage(), processing: processing)
      let size = try spec.canvas(
        original.extent.size, frames: frames.count, processing: processing)
      arrays = try frames.map { frame in
        try Task.checkCancellation()
        let frameImage = try MediaProcessing.apply(
          frame.image.asCIImage(), processing: processing)
        guard frameImage.extent.size == original.extent.size else {
          throw VLMError.processing("Use uniform video frame dimensions.")
        }
        return spec.render(frameImage, canvas: size, frames: frames.count).asMLXArray()
      }
      times = frames.map(\.timeStamp.seconds)
    } else {
      let targetFPS: (CMTime) -> Double = { _ in settings.fps }
      let decoded = try await MediaProcessing.asProcessedSequence(
        source,
        processing: processing.video,
        targetFPS: targetFPS,
        maxFrames: settings.maxFrames
      ) { frame, count in
        let frameImage = try MediaProcessing.apply(
          frame.image.asCIImage(), processing: processing)
        let size = try spec.canvas(
          frameImage.extent.size, frames: count, processing: processing)
        let value = spec.render(frameImage, canvas: size, frames: count)
        return UserInput.VideoFrame(image: .ciImage(value), timeStamp: frame.timeStamp)
      }
      arrays = decoded.frames
      times = decoded.timestamps.map(\.seconds)
    }
    guard !arrays.isEmpty, arrays.count == times.count,
      times.allSatisfy({ $0.isFinite && $0 >= 0 }),
      zip(times, times.dropFirst()).allSatisfy({ $0 <= $1 }),
      arrays.allSatisfy({ $0.shape == arrays[0].shape })
    else {
      throw VLMError.processing("Check GLM-5 Next video frame dimensions and timestamps.")
    }
    let (pixels, grid) = try spec.pack(arrays)
    return Clip(pixels: pixels, grid: grid, times: times)
  }

  private func append(
    _ clip: Clip, model: GLM5NextVisionConfiguration, tokens: inout [Int]
  ) {
    let count = clip.grid.h * clip.grid.w / GLM5ImageGrid.mergedArea
    for pair in 0..<clip.grid.t {
      tokens.append(model.imageStartTokenId)
      tokens += repeatElement(model.imageTokenId, count: count)
      tokens.append(model.imageEndTokenId)
      let timestamp = String(
        format: "%.1f seconds",
        locale: Locale(identifier: "en_US_POSIX"),
        clip.times[GLM5ImageGrid.temporal * pair])
      tokens += tokenizer.encode(text: timestamp, addSpecialTokens: false)
    }
  }

  func prepare(input: UserInput) async throws -> LMInput {
    guard let model, input.audios.isEmpty else {
      throw VLMError.processing("Load a GLM-5 Next vision checkpoint and omit audio.")
    }
    let prompt = try render(input, model: model)
    let limit = model.language.maxPositionEmbeddings
    guard !prompt.isEmpty, prompt.count <= limit,
      prompt.count(where: { $0 == model.imageTokenId }) == input.images.count,
      prompt.count(where: { $0 == model.videoTokenId }) == input.videos.count
    else {
      throw VLMError.processing(
        "Match GLM-5 Next media placeholders and attachments within the context.")
    }
    var images = [MLXArray]()
    var videos = [MLXArray]()
    var stills = [THW]()
    var clips = [THW]()
    var tokens = [Int]()
    for (index, token) in prompt.enumerated() {
      if token == model.imageTokenId {
        try Task.checkCancellation()
        guard index > 0, index + 1 < prompt.count, prompt[index - 1] == model.imageStartTokenId,
          prompt[index + 1] == model.imageEndTokenId
        else {
          throw VLMError.processing(
            "Check the image delimiters in the GLM-5 Next template.")
        }
        let source = try MediaProcessing.apply(
          input.images[images.count].asCIImage(), processing: input.processing)
        let size = try image.settings.canvas(
          source.extent.size, frames: 1, processing: input.processing)
        let pixels = image.settings.render(source, canvas: size, frames: 1).asMLXArray()
        let (patches, grid) = try image.settings.pack([pixels])
        images.append(patches)
        stills.append(grid)
        tokens += repeatElement(token, count: grid.product / GLM5ImageGrid.mergedArea)
      } else if token == model.videoTokenId {
        guard index > 0, index + 1 < prompt.count, prompt[index - 1] == model.videoStartTokenId,
          prompt[index + 1] == model.videoEndTokenId
        else {
          throw VLMError.processing(
            "Check the video delimiters in the GLM-5 Next template.")
        }
        let clip = try await frames(input.videos[videos.count], processing: input.processing)
        videos.append(clip.pixels)
        clips.append(clip.grid)
        append(clip, model: model, tokens: &tokens)
      } else {
        tokens.append(token)
      }
      guard tokens.count <= limit else {
        throw VLMError.processing("The GLM-5 Next prompt exceeds its context.")
      }
    }
    return LMInput(
      text: .init(tokens: MLXArray(tokens, [1, tokens.count])),
      image: images.isEmpty ? nil : .init(pixels: concatenated(images), frames: stills),
      video: videos.isEmpty ? nil : .init(pixels: concatenated(videos), frames: clips))
  }
}
