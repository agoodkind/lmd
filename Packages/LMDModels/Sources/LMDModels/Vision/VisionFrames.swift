//
//  VisionFrames.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import CoreImage
import CoreMedia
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
    // The caller can supply frames at uneven intervals. Preserve those sample times.
    if case .frames(let frames) = video.source {
      guard !frames.isEmpty, frames.count <= count.maximum else {
        throw VLMError.processing(count.error)
      }
      let pixels = try frames.map { source in
        try autoreleasepool {
          let image = try transform(source.image.asCIImage(), frames.count)
          let pixels = MediaProcessing.asMLXArray(image)
          eval(pixels)
          return pixels
        }
      }
      return (pixels, frames.map(\.timeStamp.seconds))
    }
    let targetFPS: (CMTime) -> Double = { _ in defaultFPS }
    let sequence = try await MediaProcessing.asProcessedSequence(
      video,
      processing: processing,
      targetFPS: targetFPS,
      maxFrames: count.maximum
    ) { source, count in
      let image = try transform(source.image.asCIImage(), count)
      return VideoFrame(image: .ciImage(image), timeStamp: source.timeStamp)
    }
    return (sequence.frames, sequence.timestamps.map(\.seconds))
  }
}
