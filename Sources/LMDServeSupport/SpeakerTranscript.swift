//
//  SpeakerTranscript.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "SpeakerTranscript")

public struct SpeakerTranscript: Codable, Sendable {
  public struct Segment: Codable, Sendable {
    let type: String
    let id: String
    let speaker: String
    let start: Double
    var end: Double
    var text: String
  }

  struct Activity: Codable, Sendable {
    let speaker: String
    let start: Double
    var end: Double
  }

  struct Usage: Codable, Sendable {
    let type: String
    let seconds: Int
  }

  let task: String
  let text: String
  let duration: Double
  let segments: [Segment]
  let speakerActivity: [Activity]?
  let usage: Usage

  private enum CodingKeys: String, CodingKey {
    case task, text, duration, segments, usage
    case speakerActivity = "speaker_activity"
  }

  init(duration: Double, segments: [Segment], speakerActivity: [Activity]? = nil) {
    task = "transcribe"
    text = segments.map(\.text).joined().trimmingCharacters(in: .whitespacesAndNewlines)
    self.duration = duration
    self.segments = segments
    self.speakerActivity = speakerActivity
    usage = Usage(type: "duration", seconds: Int(ceil(duration)))
    log.debug("transcript.aligned segments=\(segments.count, privacy: .public)")
  }
}
