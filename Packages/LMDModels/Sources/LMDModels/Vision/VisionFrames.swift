//
//  VisionFrames.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import AVFoundation
import CoreImage
import MLX
import MLXLMCommon
import MLXVLM

enum VisionFrames {
  static func normalized(
    _ image: CIImage,
    size: CGSize,
    mean: [CGFloat],
    std: [CGFloat]
  ) -> CIImage {
    let resized = MediaProcessing.resampleBicubic(
      MediaProcessing.inSRGBToneCurveSpace(image),
      to: size
    )
    let blue = 2
    return MediaProcessing.normalize(
      resized,
      mean: (mean[0], mean[1], mean[blue]),
      std: (std[0], std[1], std[blue])
    )
  }

  static func sample(
    _ video: UserInput.Video,
    processing: UserInput.VideoProcessing,
    defaultFPS: Double,
    count: (maximum: Int, error: String),
    transform: (CIImage, Int) throws -> CIImage
  ) async throws -> (pixels: [MLXArray], timestamps: [Double]) {
    if case .frames(let frames) = video.source,
      frames.isEmpty || frames.count > count.maximum
    {
      throw VLMError.processing(count.error)
    }
    return try await decoded(
      video,
      processing: processing,
      defaultFPS: defaultFPS,
      maximum: count.maximum,
      transform: transform)
  }

  /// Pass the number of sampled frames to the transform. The processors use that count to choose
  /// each image size.
  static func decoded(
    _ video: UserInput.Video,
    processing: UserInput.VideoProcessing,
    defaultFPS: Double,
    maximum: Int,
    transform: (CIImage, Int) throws -> CIImage
  ) async throws -> (pixels: [MLXArray], timestamps: [Double]) {
    let asset: AVURLAsset
    switch video.source {
    case .frames(let frames):
      // The caller can supply frames at uneven intervals. Preserve those sample times.
      let pixels = try frames.map { source in
        try autoreleasepool {
          let image = try transform(source.image.asCIImage(), frames.count)
          let pixels = MediaProcessing.asMLXArray(image)
          eval(pixels)
          return pixels
        }
      }
      return (pixels, frames.map(\.timeStamp.seconds))
    case .url(let url): asset = AVURLAsset(url: url)
    case .avAsset(let source): asset = source
    }
    let requested: Int
    if let frames = processing.targetFrames {
      requested = frames
    } else {
      let rate = processing.targetFramesPerSecond ?? defaultFPS
      requested = Int((try await asset.load(.duration).seconds * rate).rounded())
    }
    let count = max(min(requested, maximum), 1)
    let sequence = try await MediaProcessing.asProcessedSequence(
      .avAsset(asset),
      processing: .init(targetFrames: count),
      targetFPS: nil,
      maxFrames: count
    ) { source in
      let image = try transform(source.image.asCIImage(), count)
      return VideoFrame(image: .ciImage(image), timeStamp: source.timeStamp)
    }
    return (sequence.frames, sequence.timestamps.map(\.seconds))
  }
}
