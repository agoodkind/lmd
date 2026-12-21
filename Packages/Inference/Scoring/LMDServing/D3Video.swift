//
//  D3Video.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

@preconcurrency import AVFoundation
import AppLogger
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "D3Video")

// MARK: - D3Video

/// Qwen3.5 needs one grid per timestamp, since the intervening text splits the video tokens.
struct D3Video {
  struct Segment {
    let time: Double
    let count: Int
  }

  let processed: LMInput.ProcessedVideo?
  let clips: [[Segment]]
  private static let maximumSourcePixels = 8_294_400
  private static let maximumSeconds = 300.0
  private static let maximumTokens = 16_384
  private static let minimumPixels = 4_096
  private static let maximumPixels = 200_704
  private static let frameRates = 0.1...1_000.0
  private static let nominalFrameRate = 24.0
  private static let samplesPerSecond = 2.0
  private static let minimumFrames = 4
  private static let maximumFrames = 32
  private static let framesPerPair = 2
  private static let maximumSamples = 300_000

  init(_ urls: [String], context: ModelContext, limit: Int) async throws {
    guard !urls.isEmpty else {
      processed = nil
      clips = []
      return
    }
    guard urls.count <= limit else { throw DecisionImages.ContextLimit() }
    var layouts: [[Segment]] = []
    var pixels: [MLXArray] = []
    var grids: [THW] = []
    var tokens = 0
    for url in urls {
      var layout: [Segment] = []
      do {
        try await Self.sample(url) { pair, time, frameCount in
          let processing = UserInput.Processing(
            minPixels: (Self.minimumPixels + frameCount - 1) / frameCount,
            maxPixels: Self.maximumPixels)
          let patch = try DecisionImages.patches(
            pair,
            context: context,
            processing: processing,
            field: "videos",
            remaining: limit - tokens,
            remainingVideoTokens: Self.maximumTokens - tokens)
          tokens += patch.count
          layout.append(Segment(time: time, count: patch.count))
          pixels.append(patch.pixels)
          grids.append(patch.grid)
        }
      } catch let error as ScoringError {
        throw error
      } catch let error as DecisionImages.ContextLimit {
        throw error
      } catch {
        try Task.checkCancellation()
        throw ScoringError("videos", "Provide a complete video that AVFoundation can decode.")
      }
      layouts.append(layout)
    }
    processed = .init(pixels: concatenated(pixels), frames: grids)
    clips = layouts
  }

  static func sampleIndices(total: Int, fps: Double) throws -> [Int] {
    guard total > 0, fps.isFinite, frameRates.contains(fps),
      Double(total) / fps <= maximumSeconds
    else {
      throw ScoringError(
        "videos", "Provide a video of at most 300 seconds with valid frame timing.")
    }
    let sampled = Int(Double(total) / fps * samplesPerSecond)
    let count = min(total, maximumFrames, max(minimumFrames, sampled))
    let spacing = Double(total - 1) / Double(max(1, count - 1))
    var indices = (0..<count).map { Int((Double($0) * spacing).rounded(.toNearestOrEven)) }
    if !indices.count.isMultiple(of: framesPerPair) { indices.append(total - 1) }
    return indices
  }

  /// Read compressed sample times before decoding pixels. Decode only the chosen frame pairs.
  private static func times(_ asset: AVAsset, track: AVAssetTrack) throws -> [CMTime] {
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
    output.alwaysCopiesSampleData = false
    guard reader.canAdd(output) else {
      throw ScoringError("videos", "Cannot read the video track.")
    }
    reader.add(output)
    guard reader.startReading() else {
      throw ScoringError("videos", "Cannot start the video decoder.")
    }
    defer { reader.cancelReading() }
    var timestamps: [CMTime] = []
    while let sample = output.copyNextSampleBuffer() {
      try Task.checkCancellation()
      // AVAssetReader emits empty buffers at the track boundaries.
      guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
      let time = CMSampleBufferGetPresentationTimeStamp(sample)
      guard time.isNumeric, timestamps.count < maximumSamples else {
        throw ScoringError("videos", "Invalid video timing or too many source frames.")
      }
      timestamps.append(time)
    }
    guard reader.status == .completed, !timestamps.isEmpty else {
      throw ScoringError("videos", "Cannot read all video samples.")
    }
    return timestamps.sorted { CMTimeCompare($0, $1) < 0 }
  }

  private static func sample(
    _ url: String, consume: ([CIImage], Double, Int) throws -> Void
  ) async throws {
    let data = try DecisionMediaData.decode(
      url, kind: "video", maximumBytes: DecisionMediaData.maximumVideoBytes)
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(
      at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    defer {
      do { try FileManager.default.removeItem(at: directory) } catch {
        log.error("video.cleanup_failed error=\(error.localizedDescription, privacy: .private)")
      }
    }
    let file = directory.appendingPathComponent("clip.mov")
    try data.write(to: file, options: .withoutOverwriting)
    log.debug("video.staged bytes=\(data.count, privacy: .public)")
    let asset = AVURLAsset(
      url: file,
      options: [
        AVURLAssetReferenceRestrictionsKey: AVAssetReferenceRestrictions.forbidAll.rawValue
      ])
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
      throw ScoringError("videos", "Provide a video track.")
    }
    let size = try await track.load(.naturalSize)
    let duration = try await asset.load(.duration).seconds
    guard size.width > 0, size.height > 0, size.width * size.height <= CGFloat(maximumSourcePixels),
      duration.isFinite, duration > 0, duration <= maximumSeconds
    else {
      throw ScoringError(
        "videos", "Use at most 8,294,400 pixels per frame and 300 seconds per video.")
    }
    let timestamps = try times(asset, track: track)
    let nominal = Double(try await track.load(.nominalFrameRate))
    let fps = frameRates.contains(nominal) ? nominal : nominalFrameRate
    let indices = try sampleIndices(total: timestamps.count, fps: fps)
    let generator = AVAssetImageGenerator(asset: asset)
    generator.appliesPreferredTrackTransform = true
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    var frameSize: CGSize?
    for start in stride(from: 0, to: indices.count, by: framesPerPair) {
      var pair: [CIImage] = []
      for index in indices[start...start + 1] {
        try Task.checkCancellation()
        let sample = try await generator.image(at: timestamps[index])
        let image = CIImage(cgImage: sample.image)
        let extent = image.extent.size
        guard extent.width * extent.height <= CGFloat(maximumSourcePixels),
          frameSize == nil || frameSize == extent
        else {
          throw ScoringError("videos", "Use a single frame size within the video resolution limit.")
        }
        frameSize = extent
        pair.append(image)
      }
      let first = Double(indices[start]) / fps
      let last = Double(indices[start + 1]) / fps
      try consume(pair, (first + last) / Double(framesPerPair), indices.count)
    }
  }
}
