//
//  MiniMaxM3VLProcessor.swift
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

// MARK: - MiniMaxM3Markers

struct MiniMaxM3Markers {
  let image: Int
  let video: Int
  let start: Int
  let end: Int

  init(_ tokenizer: any Tokenizer) throws {
    func id(_ token: String) throws -> Int {
      guard let marker = tokenizer.convertTokenToId(token), marker >= 0,
        tokenizer.convertIdToToken(marker) == token
      else { throw VLMError.processing("Missing MiniMax M3 token \(token).") }
      return marker
    }
    image = try id("]<]image[>[")
    video = try id("]<]video[>[")
    start = try id("]<]start of image[>[")
    end = try id("]<]end of image[>[")
    let markerCount = 4
    guard Set([image, video, start, end]).count == markerCount else {
      throw VLMError.processing("MiniMax M3 media tokens must have distinct IDs.")
    }
  }
}

// MARK: - MiniMaxM3VLProcessorConfiguration

public struct MiniMaxM3VLProcessorConfiguration: Decodable, Sendable {
  public struct Media: Decodable, Sendable {
    public let patchSize: Int
    public let temporalPatchSize: Int
    public let mergeSize: Int
    public let minPixels: Int
    public let maxPixels: Int
    public let maxFrames: Int?
    public let maxTotalPixels: Int?
    let fps: Double?
    let imageType: String?
    let videoType: String?
    let mean: [CGFloat]
    let std: [CGFloat]
    let resize: Bool
    let normalize: Bool
    let rescale: Bool
    let rgb: Bool
    let factor: Double
    let sample: FrameSampling?

    enum FrameSampling: Decodable, Sendable {
      case enabled
      case disabled

      init(from decoder: Decoder) throws {
        let enabled = try decoder.singleValueContainer().decode(Bool.self)
        self = enabled ? .enabled : .disabled
      }
    }

    enum CodingKeys: String, CodingKey {
      case patchSize = "patch_size"
      case temporalPatchSize = "temporal_patch_size"
      case mergeSize = "merge_size"
      case minPixels = "min_pixels"
      case maxPixels = "max_pixels"
      case maxFrames = "max_frames"
      case maxTotalPixels = "max_total_pixels"
      case fps
      case imageType = "image_processor_type"
      case videoType = "video_processor_type"
      case mean = "image_mean"
      case std = "image_std"
      case resize = "do_resize"
      case normalize = "do_normalize"
      case rescale = "do_rescale"
      case rgb = "do_convert_rgb"
      case factor = "rescale_factor"
      case sample = "do_sample_frames"
    }

    func validate() throws {
      let channelMaximum: Double = 255
      let tolerance: Double = 1e-9
      let channels = 3
      guard patchSize > 0, temporalPatchSize > 0, mergeSize > 0,
        patchSize <= Int(Int32.max) / mergeSize,
        minPixels > 0, maxPixels >= minPixels, maxPixels <= Int32.max,
        (maxTotalPixels ?? 1) > 0, (maxFrames ?? 1) > 0, (fps ?? 1) > 0,
        resize, normalize, rescale, rgb, sample != .enabled,
        abs(factor - 1 / channelMaximum) < tolerance,
        mean.count == channels, mean.allSatisfy(\.isFinite),
        std.count == channels, std.allSatisfy({ $0.isFinite && $0 > 0 })
      else {
        throw VLMError.processing("Check MiniMax M3 resize and normalization settings.")
      }
    }
  }

  public let image: Media
  public let video: Media

  enum CodingKeys: String, CodingKey {
    case processor = "processor_class"
    case image = "image_processor"
    case video = "video_processor"
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    image = try fields.decode(Media.self, forKey: .image)
    video = try fields.decode(Media.self, forKey: .video)
    try image.validate()
    try video.validate()
    guard try fields.decode(String.self, forKey: .processor) == "MiniMaxM3VLProcessor",
      image.imageType == "MiniMaxM3VLImageProcessor",
      video.videoType == "MiniMaxM3VLVideoProcessor",
      image.patchSize == video.patchSize, image.mergeSize == video.mergeSize,
      image.temporalPatchSize == video.temporalPatchSize
    else { throw VLMError.processing("Use the MiniMax M3 image and video processors.") }
  }

  func validate(model: MiniMaxM3VLConfiguration) throws {
    guard image.patchSize == model.vision.patchSize, image.mergeSize == model.mergeSize,
      image.temporalPatchSize == model.temporalPatchSize
    else {
      throw VLMError.processing("MiniMax M3 patch geometry differs from the vision tower.")
    }
  }

  public static func resolve(directory: URL) throws -> Data {
    func read(_ name: String) throws -> [String: JSONValue] {
      let data = try Data(contentsOf: directory.appendingPathComponent(name))
      guard case .object(let fields) = try JSONDecoder().decode(JSONValue.self, from: data) else {
        throw VLMError.processing("Invalid MiniMax M3 metadata in \(name).")
      }
      return fields
    }
    var processor = try read("processor_config.json")
    if FileManager.default.fileExists(
      atPath: directory.appendingPathComponent("preprocessor_config.json").path)
    {
      var imageFields = try read("preprocessor_config.json")
      if let nested = processor["image_processor"] {
        guard case .object(let overrides) = nested else {
          throw VLMError.processing("Invalid MiniMax M3 image processor.")
        }
        imageFields.merge(overrides) { _, value in value }
      }
      processor["image_processor"] = .object(imageFields)
    }
    if FileManager.default.fileExists(
      atPath: directory.appendingPathComponent("video_preprocessor_config.json").path)
    {
      processor["video_processor"] = .object(try read("video_preprocessor_config.json"))
    }
    return try JSONEncoder().encode(processor)
  }
}

// MARK: - MiniMaxM3VLProcessor

public struct MiniMaxM3VLProcessor: UserInputProcessor {
  public let config: MiniMaxM3VLProcessorConfiguration
  let tokenizer: any Tokenizer

  public init(_ config: MiniMaxM3VLProcessorConfiguration, tokenizer: any Tokenizer) {
    self.config = config
    self.tokenizer = tokenizer
  }

  private func normalized(
    _ image: CIImage,
    media: MiniMaxM3VLProcessorConfiguration.Media,
    processing: UserInput.Processing,
    frames: Int
  ) throws -> CIImage {
    let input = MediaProcessing.apply(image, processing: processing)
    let extent = input.extent
    guard let height = Int(exactly: extent.height), let width = Int(exactly: extent.width),
      height > 0, width > 0, height <= Int32.max, width <= Int32.max
    else { throw VLMError.imageProcessingFailure("Invalid MiniMax M3 frame dimensions.") }
    let minimum = processing.minPixels ?? media.minPixels
    let maximum = processing.maxPixels ?? media.maxPixels
    guard minimum > 0, maximum >= minimum, maximum <= Int32.max, frames > 0 else {
      throw VLMError.processing("Invalid MiniMax M3 frame budget.")
    }
    let (targetHeight, targetWidth) = try QwenVL.roundedTargetSize(
      height: height,
      width: width,
      factor: media.patchSize * media.mergeSize,
      minPixels: minimum,
      maxPixels: maximum,
      clampMinimumSide: true)
    let imageBudget = 12_845_056
    let videoBudget = 301_056_000
    let budget = media.maxTotalPixels ?? (media.videoType == nil ? imageBudget : videoBudget)
    guard targetHeight > 0, targetWidth > 0, targetHeight <= budget / targetWidth / frames else {
      throw VLMError.processing("MiniMax M3 media exceeds the configured pixel budget.")
    }
    let resized = MediaProcessing.resampleBicubic(
      MediaProcessing.inSRGBToneCurveSpace(input),
      to: CGSize(width: targetWidth, height: targetHeight))
    let blue = 2
    return MediaProcessing.normalize(
      resized,
      mean: (media.mean[0], media.mean[1], media.mean[blue]),
      std: (media.std[0], media.std[1], media.std[blue]))
  }

  func patches(_ frames: [MLXArray]) throws -> (MLXArray, THW) {
    guard let first = frames.first, frames.allSatisfy({ $0.shape == first.shape }) else {
      throw VLMError.processing("Use uniform, nonempty MiniMax M3 video frames.")
    }
    return try QwenVL.patchify(
      images: frames,
      mergeSize: config.image.mergeSize,
      patchSize: config.image.patchSize,
      temporalPatchSize: config.image.temporalPatchSize)
  }

  private func videoFrames(
    _ video: UserInput.Video, processing: UserInput.Processing
  ) async throws -> ([MLXArray], [Double]) {
    let media = config.video
    let defaultLimit = 768
    let maximum = media.maxFrames ?? defaultLimit
    func frame(_ source: VideoFrame, _ count: Int) throws -> VideoFrame {
      let image = try normalized(
        source.image.asCIImage(), media: media, processing: processing, frames: count)
      return VideoFrame(image: .ciImage(image), timeStamp: source.timeStamp)
    }
    if case .frames(let frames) = video.source {
      guard !frames.isEmpty, frames.count <= maximum else {
        throw VLMError.processing("Check the MiniMax M3 video frame count.")
      }
      let pixels = try frames.map { source in
        MediaProcessing.asMLXArray(try frame(source, frames.count).image.asCIImage())
      }
      return (pixels, frames.map(\.timeStamp.seconds))
    }
    let targetFPS: (CMTime) -> Double = { _ in media.fps ?? 1 }
    let sequence = try await MediaProcessing.asProcessedSequence(
      video,
      processing: processing.video,
      targetFPS: targetFPS,
      maxFrames: maximum
    ) { try frame($0, $1) }
    return (sequence.frames, sequence.timestamps.map(\.seconds))
  }

  public func prepare(input: UserInput) async throws -> LMInput {
    guard input.audios.isEmpty else {
      throw VLMError.processing("MiniMax M3 does not accept audio.")
    }
    let ids = try MiniMaxM3Markers(tokenizer)
    let messages = Qwen2VLMessageGenerator().generate(from: input)
    let prompt = try tokenizer.applyChatTemplate(
      messages: messages, tools: input.tools, additionalContext: input.additionalContext)
    guard prompt.count(where: { $0 == ids.image }) == input.images.count,
      prompt.count(where: { $0 == ids.video }) == input.videos.count
    else {
      throw VLMError.processing("MiniMax M3 media markers must match the supplied inputs.")
    }
    let merge = config.image.mergeSize
    var images = [MLXArray]()
    var videos = [MLXArray]()
    var imageGrids = [THW]()
    var videoGrids = [THW]()
    var tokens = [Int]()
    func insert(_ token: Int, count: Int) {
      tokens.append(ids.start)
      tokens.append(contentsOf: repeatElement(token, count: count))
      tokens.append(ids.end)
    }
    for token in prompt {
      if token == ids.image {
        let image = try normalized(
          input.images[images.count].asCIImage(),
          media: config.image,
          processing: input.processing,
          frames: 1)
        let (pixels, grid) = try patches([MediaProcessing.asMLXArray(image)])
        images.append(pixels)
        imageGrids.append(grid)
        insert(token, count: grid.product / (merge * merge))
      } else if token == ids.video {
        let (frames, times) = try await videoFrames(
          input.videos[videos.count], processing: input.processing)
        let (pixels, grid) = try patches(frames)
        videos.append(pixels)
        videoGrids.append(grid)
        for step in 0..<grid.t {
          let time = times[step * config.video.temporalPatchSize]
          guard time.isFinite, time >= 0 else {
            throw VLMError.processing("Invalid MiniMax M3 video timestamp.")
          }
          let label = String(
            format: "]<]%.1f seconds[>[",
            locale: Locale(identifier: "en_US_POSIX"),
            time)
          tokens += tokenizer.encode(text: label, addSpecialTokens: false)
          insert(token, count: grid.h * grid.w / (merge * merge))
        }
      } else {
        tokens.append(token)
      }
    }
    return LMInput(
      text: .init(tokens: MLXArray(tokens)),
      image: images.isEmpty ? nil : .init(pixels: concatenated(images), frames: imageGrids),
      video: videos.isEmpty ? nil : .init(pixels: concatenated(videos), frames: videoGrids))
  }
}
