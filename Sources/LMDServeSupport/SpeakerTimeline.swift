//
//  SpeakerTimeline.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "SpeakerTimeline")

public struct SpeakerTimeline {
  public static let sampleRate = 16_000
  public static let windowSamples = 160_000
  public static let frames = 589
  public static let channels = 3
  public static let dimensions = 256

  private static let third = 2
  // pyannote segmentation 3.0 encodes silence, three single speakers and three pairs.
  private static let classes = [[], [0], [1], [third], [0, 1], [0, third], [1, third]]
  private static let frameSeconds = Double(windowSamples) / Double(sampleRate * frames)
  private static let maximumCosineDistance = 0.65

  private typealias Failure = MediaRecognition.Failure

  public struct Word: Sendable {
    let start: Double
    let end: Double
    let text: String

    public init(start: Double, end: Double, text: String) {
      self.start = start
      self.end = end
      self.text = text
    }
  }

  private var centroids: [[Double]] = []
  private var labels: [[Int]] = []

  public init() {
    log.debug("speakers.timeline_started")
  }

  public static func masks(scores: [Float], validSamples: Int) throws -> [Float] {
    guard (1...windowSamples).contains(validSamples),
      scores.count == frames * classes.count, scores.allSatisfy(\.isFinite)
    else { throw Failure.unavailable("Invalid speaker segmentation output.") }
    var mask = [Float](repeating: 0, count: channels * frames)
    for frame in 0..<frames where frame * windowSamples < validSamples * frames {
      let offset = frame * classes.count
      let winner = classes.indices.max { scores[offset + $0] < scores[offset + $1] }
      guard let winner else { throw Failure.unavailable("Missing speaker activity scores.") }
      for channel in classes[winner] { mask[channel * frames + frame] = 1 }
    }
    return mask
  }

  public mutating func append(masks: [Float], embeddings: [Float]) throws {
    guard masks.count == Self.channels * Self.frames,
      embeddings.count == Self.channels * Self.dimensions
    else { throw Failure.unavailable("Speaker model dimensions do not match.") }
    var local = [[Int]](repeating: [], count: Self.frames)
    var used = Set<Int>()
    for channel in 0..<Self.channels {
      let activeFrames = (0..<Self.frames).filter { masks[channel * Self.frames + $0] > 0 }
      guard !activeFrames.isEmpty else { continue }
      let offset = channel * Self.dimensions
      let samples = embeddings[offset..<(offset + Self.dimensions)].map(Double.init)
      let vector = try Self.normalized(samples)
      let label = try match(vector, excluding: used)
      used.insert(label)
      for frame in activeFrames { local[frame].append(label) }
    }
    labels.append(contentsOf: local)
    let count = centroids.count
    log.debug("speakers.window_analyzed count=\(count, privacy: .public)")
  }

  // A segmentation channel can correspond to a different voice in each window.
  // Match normalized embeddings to running voice centroids within this recording.
  private mutating func match(_ vector: [Double], excluding used: Set<Int>) throws -> Int {
    var best: Int?
    var distance = Self.maximumCosineDistance
    for index in centroids.indices where !used.contains(index) {
      let center = try Self.normalized(centroids[index])
      let similarity = zip(center, vector).reduce(0.0) { $0 + $1.0 * $1.1 }
      if 1 - similarity < distance {
        distance = 1 - similarity
        best = index
      }
    }
    if let best {
      centroids[best] = zip(centroids[best], vector).map(+)
      return best
    }
    centroids.append(vector)
    return centroids.count - 1
  }

  private static func normalized(_ vector: [Double]) throws -> [Double] {
    let norm = sqrt(vector.reduce(0.0) { $0 + $1 * $1 })
    guard norm.isFinite, norm > 0 else {
      throw Failure.unavailable("The speaker model could not extract a voice embedding.")
    }
    return vector.map { $0 / norm }
  }

  private func speaker(start: Double, end: Double) -> String {
    let first = min(labels.count, Int(start / Self.frameSeconds))
    let last = min(labels.count, Int(ceil(end / Self.frameSeconds)))
    var overlap: [Int: Double] = [:]
    for frame in first..<last {
      let time = Double(frame) * Self.frameSeconds
      let seconds = min(end, time + Self.frameSeconds) - max(start, time)
      for label in labels[frame] { overlap[label, default: 0] += seconds }
    }
    let ordered = overlap.sorted { left, right in
      if left.value == right.value { return left.key < right.key }
      return left.value > right.value
    }
    guard let best = ordered.first, best.value > 0 else { return "unknown" }
    return "speaker_\(best.key)"
  }

  public func transcript(words: [Word], duration: Double) throws -> SpeakerTranscript {
    guard duration.isFinite, duration > 0, duration <= Double(labels.count) * Self.frameSeconds
    else {
      throw Failure.unavailable("The speaker timeline does not cover the recording.")
    }
    var segments: [SpeakerTranscript.Segment] = []
    for word in words {
      guard word.start.isFinite, word.end.isFinite, word.start >= 0, word.end >= word.start else {
        throw Failure.unavailable("Apple Speech did not return valid word times.")
      }
      let start = min(duration, word.start)
      let end = min(duration, word.end)
      let label = speaker(start: start, end: end)
      if let last = segments.indices.last, segments[last].speaker == label {
        segments[last].end = max(end, segments[last].end)
        segments[last].text += word.text
      } else {
        segments.append(
          .init(
            type: "transcript.text.segment",
            id: "seg_\(segments.count)",
            speaker: label,
            start: start,
            end: end,
            text: word.text
          ))
      }
    }
    if !segments.isEmpty, segments.allSatisfy({ $0.speaker == "unknown" }) {
      throw Failure.unavailable("Speaker activity did not overlap the transcription.")
    }
    return SpeakerTranscript(duration: duration, segments: segments)
  }
}
