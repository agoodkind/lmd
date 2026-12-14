//
//  AudioTranscriptionTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import Foundation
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
