//
//  AudioTranscriptionTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class AudioTranscriptionTests: XCTestCase {
  private let contentType = #"multipart/form-data; boundary="sound""#

  private func upload(_ fields: [(String, String)], audio: Data) -> Data {
    var data = Data()
    for (name, value) in fields {
      let part = "--sound\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n"
      data.append(contentsOf: part.utf8)
    }
    let file = "--sound\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.WAV\"\r\n"
    data.append(contentsOf: file.utf8)
    data.append(contentsOf: "Content-Type: audio/wav\r\n\r\n".utf8)
    data.append(audio)
    data.append(contentsOf: "\r\n--sound--\r\n".utf8)
    return data
  }

  func testPreservesBinaryFileAndLanguage() async throws {
    struct Transcript: Decodable {
      let text: String
    }
    let audio = Data([255, 0, 128]) + Data("\r\n--sound-alike\r\n".utf8)
    let body = upload([("model", "apple-speech"), ("language", "fr")], audio: audio)
    let request = try AudioTranscription.parse(contentType: contentType, body: body)
    expect(request.streaming) == false
    let reply = try await AudioTranscription.handle(request) { input in
      guard input.audio == audio, input.fileExtension == "wav", input.language == "fr",
        !input.diarize
      else {
        throw AudioTranscription.Failure.invalid("Unexpected input.")
      }
      return .text("Café.")
    }
    let result = try JSONDecoder().decode(Transcript.self, from: reply.body)
    expect(reply.contentType) == "application/json"
    expect(result.text) == "Café."
  }

  func testPlainTextWithoutLanguage() async throws {
    let body = upload([("model", "apple-speech"), ("response_format", "text")], audio: Data([1]))
    let request = try AudioTranscription.parse(contentType: contentType, body: body)
    let reply = try await AudioTranscription.handle(request) { input in
      guard input.language == nil else {
        throw AudioTranscription.Failure.invalid("Unexpected language.")
      }
      return .text("Hello.")
    }
    expect(reply.contentType) == "text/plain; charset=utf-8"
    expect(String(data: reply.body, encoding: .utf8)) == "Hello."
  }

  func testStreamFieldSelectsResponseWithoutChangingRecognitionInput() throws {
    let fields = [("model", "apple-speech"), ("language", "en-US"), ("response_format", "text")]
    let audio = Data([0, 255, 128])
    let body = upload(fields, audio: audio)
    let original = try AudioTranscription.parse(contentType: contentType, body: body)
    for (value, streaming) in [("true", true), ("1", true), ("FALSE", false), ("0", false)] {
      let data = upload(fields + [("stream", value)], audio: audio)
      let request = try AudioTranscription.parse(contentType: contentType, body: data)
      expect(request.streaming) == streaming
      expect(request.input) == original.input
    }
  }

  func testNonstreamingHandlerRejectsStreamingBeforeRecognition() async throws {
    let body = upload([("model", "apple-speech"), ("stream", "true")], audio: Data([1]))
    let request = try AudioTranscription.parse(contentType: contentType, body: body)
    do {
      _ = try await AudioTranscription.handle(request) { _ in
        throw AudioTranscription.Failure.unavailable("Unexpected transcription request.")
      }
      fail("The nonstreaming handler accepted a streaming upload.")
    } catch let failure as AudioTranscription.Failure {
      guard case .invalid = failure else { throw failure }
    }
  }

  func testDiarizedUploadRetainsVoiceLabelsWhenChannelsSwap() async throws {
    let width = SpeakerTimeline.dimensions
    var vectors = [Float](repeating: 0, count: SpeakerTimeline.channels * width)
    vectors[0] = 1
    vectors[width + 1] = 1
    var scores = [Float](repeating: -1, count: SpeakerTimeline.frames * 7)
    for index in 0..<SpeakerTimeline.frames {
      let selected = index < SpeakerTimeline.frames / 2 ? 1 : 2
      scores[index * 7 + selected] = 0
    }
    let masks = try SpeakerTimeline.masks(
      scores: scores, validSamples: SpeakerTimeline.windowSamples)
    var timeline = SpeakerTimeline()
    try timeline.append(masks: masks, embeddings: vectors)
    vectors.swapAt(0, 1)
    vectors.swapAt(width, width + 1)
    try timeline.append(masks: masks, embeddings: vectors)
    let transcript = try timeline.transcript(
      words: [
        .init(start: 1, end: 2, text: "Hello."),
        .init(start: 7, end: 8, text: " Hi."),
        .init(start: 11, end: 12, text: " Welcome."),
        .init(start: 17, end: 20, text: " Thanks."),
      ],
      duration: 19.5
    )
    let fields = [
      ("model", "apple-speech"), ("response_format", "diarized_json"),
      ("chunking_strategy", "auto"), ("stream", "false"),
    ]
    let body = upload(fields, audio: Data([1]))
    let request = try AudioTranscription.parse(contentType: contentType, body: body)
    let reply = try await AudioTranscription.handle(request) { input in
      guard input.diarize else { throw AudioTranscription.Failure.invalid("Expected diarization.") }
      let bytes = try PropertyListEncoder().encode(MediaRecognition.Reply.diarized(transcript))
      return try PropertyListDecoder().decode(MediaRecognition.Reply.self, from: bytes)
    }
    let decoded = try JSONDecoder().decode(SpeakerTranscript.self, from: reply.body)
    expect(decoded.task) == "transcribe"
    expect(decoded.usage.type) == "duration"
    expect(decoded.usage.seconds) == 20
    expect(decoded.text) == "Hello. Hi. Welcome. Thanks."
    expect(decoded.segments.map(\.speaker)) == ["speaker_0", "speaker_1", "speaker_0"]
    expect(decoded.segments.map(\.id)) == ["seg_0", "seg_1", "seg_2"]
    expect(decoded.segments.last?.end) == 19.5
    expect(decoded.segments.first?.type) == "transcript.text.segment"
    let json = try JSONDecoder().decode([String: JSONValue].self, from: reply.body)
    expect(json.keys.contains("speaker_activity")) == true
    expect(decoded.speakerActivity?.map(\.speaker)) == ["speaker_0", "speaker_1", "speaker_0"]
  }

  func testRejectsInvalidRequestsBeforeTranscription() throws {
    let model = ("model", "apple-speech")
    let audio = Data([1])
    let invalid = [
      upload([], audio: audio),
      upload([model, model], audio: audio),
      upload([model], audio: Data()),
      upload([("model", "unknown")], audio: audio),
      upload([model, ("response_format", "verbose_json")], audio: audio),
      upload([model, ("stream", "yes")], audio: audio),
      upload([model, ("stream", "2")], audio: audio),
      upload([model, ("stream", "1"), ("stream", "0")], audio: audio),
      upload([model, ("stream", "true"), ("response_format", "srt")], audio: audio),
      upload([model, ("response_format", "diarized_json"), ("stream", "true")], audio: audio),
      upload([model, ("response_format", "diarized_json"), ("stream", "1")], audio: audio),
      upload(
        [model, ("response_format", "diarized_json"), ("chunking_strategy", "manual")], audio: audio
      ),
      upload([model, ("prompt", "unexpected")], audio: audio),
      Data(upload([model], audio: audio).dropLast(5)),
    ]
    for body in invalid {
      do {
        _ = try AudioTranscription.parse(contentType: contentType, body: body)
        fail("The parser accepted an invalid upload.")
      } catch let failure as AudioTranscription.Failure {
        guard case .invalid(let message) = failure else { throw failure }
        expect(message.isEmpty) == false
      }
    }
  }

  func testWhisperRejectsUnsupportedFieldsBeforeSelectingWeights() {
    for field in [
      ("response_format", "diarized_json"), ("chunking_strategy", "auto"),
      ("prompt", "word"), ("temperature", "0.7"), ("timestamp_granularities[]", "word"),
    ] {
      let data = upload([("model", "vendor/whisper"), field], audio: Data([1]))
      expect {
        try AudioTranscription.parse(contentType: self.contentType, body: data) { _, _ in
          fail("The parser must reject unsupported settings before selecting a checkpoint.")
          throw AudioTranscription.Failure.unavailable("Unexpected lookup.")
        }
      }.to(throwError())
    }
  }

  func testReportsMissingSpeechAssets() async throws {
    let body = upload([("model", "apple-speech")], audio: Data([1]))
    let request = try AudioTranscription.parse(contentType: contentType, body: body)
    let missing = AudioTranscription.Failure.unavailable("Missing speech assets.")
    do {
      _ = try await AudioTranscription.handle(request) { _ in
        throw missing
      }
      fail("The request succeeded without speech assets.")
    } catch let failure as AudioTranscription.Failure {
      guard failure == missing else { throw failure }
      return
    }
  }
}

// MARK: - Speaker identity across overlapping analysis windows

extension AudioTranscriptionTests {
  private func appendWindow(
    to timeline: inout SpeakerTimeline,
    voices: [Int],
    overlapping: Bool,
    activity: (Int) -> [Int]
  ) throws {
    let width = SpeakerTimeline.dimensions
    let count = SpeakerTimeline.frames
    var vectors = [Float](repeating: 0, count: SpeakerTimeline.channels * width)
    for (channel, voice) in voices.enumerated() { vectors[channel * width + voice] = 1 }
    var masks = [Float](repeating: 0, count: SpeakerTimeline.channels * count)
    for frame in 0..<count {
      for channel in activity(frame) { masks[channel * count + frame] = 1 }
    }
    try timeline.append(masks: masks, embeddings: vectors, overlapping: overlapping)
  }

  func testSharedSpeechPreservesIdentityWhenTheChannelAndEmbeddingChange() throws {
    var timeline = SpeakerTimeline()
    try appendWindow(to: &timeline, voices: [0], overlapping: false) { _ in [0] }
    // The next window assigns the ongoing voice to channel 1. A new speaker on
    // channel 0 resembles the old embedding but never speaks in the shared audio.
    try appendWindow(to: &timeline, voices: [0, 1], overlapping: true) { frame in
      if frame < SpeakerTimeline.frames * 3 / 4 { return [1] }
      return [0]
    }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 6, end: 7, text: "We"),
        .init(start: 10, end: 11, text: " agree."),
        .init(start: 13, end: 14, text: " Yes."),
      ], duration: 15)
    expect(transcript.segments.map(\.speaker)) == ["speaker_0", "speaker_1"]
    expect(transcript.segments.map(\.text)) == ["We agree.", " Yes."]
    expect(transcript.segments.first?.end) == 11
  }

  func testOverlappingVoiceUpdatesIdentityAcrossSilence() throws {
    var timeline = SpeakerTimeline()
    let half = SpeakerTimeline.frames / 2
    try appendWindow(to: &timeline, voices: [0], overlapping: false) { _ in [0] }
    try appendWindow(to: &timeline, voices: [1], overlapping: true) { frame in
      frame < half ? [0] : []
    }
    try appendWindow(to: &timeline, voices: [1], overlapping: true) { frame in
      frame > half ? [0] : []
    }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 8, end: 9, text: "Wait."),
        .init(start: 17, end: 18, text: " Ready."),
      ], duration: 20)
    expect(transcript.segments.map(\.speaker)) == ["speaker_0", "speaker_0"]
    expect(transcript.segments.map(\.start)) == [8, 17]
    expect(transcript.segments.map(\.end)) == [9, 18]
    let json = try JSONEncoder().encode(transcript)
    let fields = try JSONDecoder().decode([String: JSONValue].self, from: json)
    expect(fields.keys.contains("speaker_activity")) == false
  }

  func testOppositeEmbeddingsPreserveTheLastUsableIdentity() throws {
    var timeline = SpeakerTimeline()
    try appendWindow(to: &timeline, voices: [0], overlapping: false) { _ in [0] }
    let size = SpeakerTimeline.channels * SpeakerTimeline.dimensions
    var vectors = [Float](repeating: 0, count: size)
    vectors[0] = -1
    var masks = [Float](repeating: 0, count: SpeakerTimeline.channels * SpeakerTimeline.frames)
    for frame in 0..<SpeakerTimeline.frames { masks[frame] = 1 }
    try timeline.append(masks: masks, embeddings: vectors, overlapping: true)
    try appendWindow(to: &timeline, voices: [0], overlapping: false) { _ in [0] }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 8, end: 9, text: "Still"),
        .init(start: 17, end: 18, text: " speaking."),
      ], duration: 20)
    expect(transcript.segments.map(\.speaker)) == ["speaker_0"]
  }

  func testSimultaneousSpeechCannotForceAChannelMatch() throws {
    var timeline = SpeakerTimeline()
    try appendWindow(to: &timeline, voices: [0, 1], overlapping: false) { _ in [0, 1] }
    let half = SpeakerTimeline.frames / 2
    try appendWindow(to: &timeline, voices: [1, 0, 2], overlapping: true) { frame in
      if frame < half { return [0, 1] }
      if frame < half + 100 { return [0] }
      if frame < half + 200 { return [1] }
      return [2]
    }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 10, end: 11, text: "One."),
        .init(start: 12, end: 13, text: " Two."),
        .init(start: 14, end: 15, text: " Three."),
      ], duration: 15)
    expect(transcript.segments.map(\.speaker)) == ["speaker_1", "speaker_0", "speaker_2"]
  }

  func testContinuousVoiceKeepsTiedWordsWhenTheChannelsReverse() throws {
    var timeline = SpeakerTimeline()
    let frames = SpeakerTimeline.frames
    try appendWindow(to: &timeline, voices: [0, 1], overlapping: false) { frame in
      frame < frames / 2 ? [1] : [0, 1]
    }
    try appendWindow(to: &timeline, voices: [1, 0], overlapping: true) { frame in
      frame < frames * 3 / 4 ? [0, 1] : [1]
    }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 1, end: 2, text: "Golden"),
        .init(start: 6, end: 7, text: " eagles"),
        .init(start: 10, end: 11, text: " circle."),
        .init(start: 13, end: 14, text: " Yes."),
      ], duration: 14.25)
    expect(transcript.segments.map(\.speaker)) == ["speaker_1", "speaker_0"]
    expect(transcript.segments.map(\.text)) == ["Golden eagles circle.", " Yes."]
    expect(transcript.text) == "Golden eagles circle. Yes."
    let intervals = try XCTUnwrap(transcript.speakerActivity)
    expect(intervals.map(\.speaker)) == ["speaker_1", "speaker_0"]
    let first = try XCTUnwrap(intervals.first)
    let second = try XCTUnwrap(intervals.last)
    expect(first.start) == 0
    expect(second.start).to(beCloseTo(5, within: 0.02))
    expect(first.end).to(beCloseTo(12.5, within: 0.02))
    expect(second.end) == 14.25
  }

  func testDiarizedUploadRetainsOverlappingSpeakerWithoutRecognizedWords() async throws {
    let frames = SpeakerTimeline.frames
    let overlap = (frames / 3)..<(frames * 2 / 3)
    var timeline = SpeakerTimeline()
    try appendWindow(to: &timeline, voices: [0, 1], overlapping: false) { frame in
      overlap.contains(frame) ? [0, 1] : [0]
    }
    let transcript = try timeline.transcript(
      words: [
        .init(start: 1, end: 2, text: "We"),
        .init(start: 4, end: 5, text: " continue."),
      ], duration: 8)
    let fields = [
      ("model", "apple-speech"),
      ("response_format", "diarized_json"),
      ("chunking_strategy", "auto"),
    ]
    let request = try AudioTranscription.parse(
      contentType: contentType, body: upload(fields, audio: Data([1])))
    let reply = try await AudioTranscription.handle(request) { _ in
      let bytes = try PropertyListEncoder().encode(MediaRecognition.Reply.diarized(transcript))
      return try PropertyListDecoder().decode(MediaRecognition.Reply.self, from: bytes)
    }
    let decoded = try JSONDecoder().decode(SpeakerTranscript.self, from: reply.body)
    expect(decoded.text) == "We continue."
    expect(decoded.segments.map(\.speaker)) == ["speaker_0"]
    let activity = try XCTUnwrap(decoded.speakerActivity)
    expect(activity.map(\.speaker)) == ["speaker_0", "speaker_1"]
    let second = try XCTUnwrap(activity.first { $0.speaker == "speaker_1" })
    let secondsPerFrame =
      Double(SpeakerTimeline.windowSamples) / Double(SpeakerTimeline.sampleRate * frames)
    expect(second.start) == Double(overlap.lowerBound) * secondsPerFrame
    expect(second.end) == Double(overlap.upperBound) * secondsPerFrame
  }

  func testSilenceClearsContinuityAndUnresolvedOverlapKeepsTheWords() throws {
    var timeline = SpeakerTimeline()
    try appendWindow(to: &timeline, voices: [0, 1], overlapping: false) { frame in
      if frame < SpeakerTimeline.frames / 4 { return [1] }
      if frame < SpeakerTimeline.frames / 2 { return [] }
      return [0, 1]
    }
    let ambiguous = SpeakerTimeline.Word(start: 6, end: 7, text: " Together.")
    let transcript = try timeline.transcript(
      words: [.init(start: 1, end: 2, text: "Wait."), ambiguous], duration: 8)
    expect(transcript.segments.map(\.speaker)) == ["speaker_1", "unknown"]
    let tied = try timeline.transcript(words: [ambiguous], duration: 8)
    expect(tied.segments.map(\.speaker)) == ["unknown"]
    expect(tied.text) == "Together."
    let silent = SpeakerTimeline.Word(start: 3, end: 4, text: "Silence.")
    expect(try timeline.transcript(words: [silent], duration: 8)).to(throwError())
  }
}
