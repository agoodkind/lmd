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
  private static let halves = 2
  public static let overlapSamples = windowSamples / halves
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
    let hasWordTiming: Bool

    public init(start: Double, end: Double, text: String, hasWordTiming: Bool = true) {
      self.start = start
      self.end = end
      self.text = text
      self.hasWordTiming = hasWordTiming
    }
  }

  private var centroids: [[Double]] = []
  private var labels: [[Int]] = []
  private var coveredSamples = 0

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

  public mutating func append(
    masks: [Float], embeddings: [Float], overlapping: Bool = false
  ) throws {
    guard masks.count == Self.channels * Self.frames,
      embeddings.count == Self.channels * Self.dimensions
    else { throw Failure.unavailable("Speaker model dimensions do not match.") }
    let start = overlapping ? coveredSamples - Self.overlapSamples : coveredSamples
    guard start >= 0 else { throw Failure.unavailable("Missing the first speaker window.") }
    // Each half-window spans 294.5 frames. Round absolute positions to avoid cumulative drift.
    let first = (start * Self.frames + Self.windowSamples - 1) / Self.windowSamples
    let shared = labels.count - first
    let matches = sharedSpeakers(masks, first: first, count: shared)
    var local = [[Int]](repeating: [], count: Self.frames)
    var used = Set(matches.values)
    for channel in 0..<Self.channels {
      let activeFrames = (0..<Self.frames).filter { masks[channel * Self.frames + $0] > 0 }
      guard !activeFrames.isEmpty else { continue }
      let offset = channel * Self.dimensions
      let samples = embeddings[offset..<(offset + Self.dimensions)].map(Double.init)
      let vector = try Self.normalized(samples)
      let previous = try matches[channel] ?? match(vector, excluding: used)
      let label = updateCentroid(previous, with: vector)
      used.insert(label)
      for frame in activeFrames { local[frame].append(label) }
    }
    // Use the window with more surrounding audio on each side of the midpoint.
    let split = shared / Self.halves
    labels.replaceSubrange((first + split)..., with: local.dropFirst(split))
    coveredSamples = start + Self.windowSamples
    let count = centroids.count
    log.debug("speakers.window_analyzed count=\(count, privacy: .public)")
  }

  // A channel and a prior speaker must each account for most of the other's solo frames.
  // Simultaneous voices cannot identify which channel corresponds to which speaker.
  private func sharedSpeakers(_ masks: [Float], first: Int, count: Int) -> [Int: Int] {
    var previous = [Int: Int]()
    var current = [Int: Int]()
    var agreement = [Int: [Int: Int]]()
    for frame in 0..<count {
      let prior = labels[first + frame]
      let active = (0..<Self.channels).filter { masks[$0 * Self.frames + frame] > 0 }
      if prior.count == 1 { previous[prior[0], default: 0] += 1 }
      guard active.count == 1 else { continue }
      let channel = active[0]
      current[channel, default: 0] += 1
      if prior.count == 1 { agreement[channel, default: [:]][prior[0], default: 0] += 1 }
    }
    var matches = [Int: Int]()
    for (channel, candidates) in agreement {
      for (speaker, shared) in candidates {
        if shared > current[channel, default: 0] / Self.halves,
          shared > previous[speaker, default: 0] / Self.halves
        {
          matches[channel] = speaker
        }
      }
    }
    return matches
  }

  // A segmentation channel can correspond to a different voice in each window.
  // Match normalized embeddings to running voice centroids within this recording.
  private func match(_ vector: [Double], excluding used: Set<Int>) throws -> Int? {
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
    return best
  }

  private mutating func updateCentroid(_ previous: Int?, with vector: [Double]) -> Int {
    if let previous {
      let sum = zip(centroids[previous], vector).map(+)
      // Opposite embeddings cancel out. Keep the last usable direction in that case.
      if sum.contains(where: { $0 != 0 }) { centroids[previous] = sum }
      return previous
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

  private func speakers(start: Double, end: Double) -> [Int] {
    let first = min(labels.count, Int(start / Self.frameSeconds))
    let last = min(labels.count, Int(ceil(end / Self.frameSeconds)))
    var overlap: [Int: Double] = [:]
    for frame in first..<last {
      let time = Double(frame) * Self.frameSeconds
      let seconds = min(end, time + Self.frameSeconds) - max(start, time)
      for label in labels[frame] { overlap[label, default: 0] += seconds }
    }
    guard let best = overlap.values.max(), best > 0 else { return [] }
    return overlap.compactMap { $0.value == best ? $0.key : nil }
  }

  private func continuous(_ speaker: Int, from previous: Double, through end: Double) -> Bool {
    guard previous <= end else { return false }
    let first = max(0, Int(ceil(previous / Self.frameSeconds)) - 1)
    let last = min(labels.count, Int(ceil(end / Self.frameSeconds)))
    return first < last && labels[first..<last].allSatisfy { $0.contains(speaker) }
  }

  // Each speaker has independent activity intervals, including speech without recognized words.
  private func activity(duration: Double) -> [SpeakerTranscript.Activity]? {
    var intervals: [SpeakerTranscript.Activity] = []
    var latest: [Int: Int] = [:]
    for (frame, active) in labels.enumerated() {
      let start = Double(frame) * Self.frameSeconds
      guard start < duration else { break }
      let end = min(duration, Double(frame + 1) * Self.frameSeconds)
      for speaker in active.sorted() {
        if let index = latest[speaker], intervals[index].end == start {
          intervals[index].end = end
        } else {
          latest[speaker] = intervals.count
          intervals.append(.init(speaker: "speaker_\(speaker)", start: start, end: end))
        }
      }
    }
    return latest.count > 1 ? intervals : nil
  }

  private func containsSilence(from end: Double, to start: Double) -> Bool {
    // Only consider whole frames between the words.
    let first = Int(ceil(end / Self.frameSeconds))
    let last = min(labels.count, Int(start / Self.frameSeconds))
    guard first < last else { return false }
    return labels[first..<last].contains(where: \.isEmpty)
  }

  public func transcript(words: [Word], duration: Double) throws -> SpeakerTranscript {
    guard duration.isFinite, duration > 0, duration <= Double(labels.count) * Self.frameSeconds
    else {
      throw Failure.unavailable("The speaker timeline does not cover the recording.")
    }
    var segments: [SpeakerTranscript.Segment] = []
    var hasTimedWords = false
    var matched = false
    var previous: (speaker: Int, end: Double)?
    for word in words {
      guard word.start.isFinite, word.end.isFinite, word.start >= 0, word.end >= word.start else {
        throw Failure.unavailable("Apple Speech did not return valid word times.")
      }
      let start = min(duration, word.start)
      let end = min(duration, word.end)
      if word.hasWordTiming { hasTimedWords = true }
      let candidates = word.hasWordTiming ? speakers(start: start, end: end) : []
      if !candidates.isEmpty { matched = true }
      if candidates.count == 1 {
        previous = (candidates[0], end)
      } else if let prior = previous, candidates.contains(prior.speaker),
        continuous(prior.speaker, from: prior.end, through: end)
      {
        previous = (prior.speaker, end)
      } else {
        previous = nil
      }
      let label = previous.map { "speaker_\($0.speaker)" } ?? "unknown"
      if let last = segments.indices.last, segments[last].speaker == label,
        !containsSilence(from: segments[last].end, to: start)
      {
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
    if hasTimedWords, !matched {
      throw Failure.unavailable("Speaker activity did not overlap the transcription.")
    }
    return SpeakerTranscript(
      duration: duration, segments: segments, speakerActivity: activity(duration: duration))
  }
}
