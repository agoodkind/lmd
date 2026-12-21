//
//  RealtimeSpeechTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import LMDServeSupport

final class RealtimeSpeechTests: XCTestCase {
  func testControlSelectsAppleSpeechAndValidatesPCM16Samples() throws {
    let start = #"{"type":"start","model":"apple-speech","language":"en-US"}"#
    expect(try RealtimeSpeech.control(start)) == .start(language: "en-US")
    expect(try RealtimeSpeech.control(#"{"type":"stop"}"#)) == .stop
    let invalid = [
      #"{"type":"start"}"#, #"{"type":"start","model":"invalid"}"#,
      #"{"type":"start","model":"apple-speech","language":"en US"}"#,
      #"{"type":"append"}"#, "not JSON",
    ]
    for message in invalid {
      expect(try RealtimeSpeech.control(message)).to(throwError())
    }
    let chunk = Data([1, 2, 3, 4])
    expect(try RealtimeSpeech.audio(chunk)) == .audio(chunk)
    for size in [0, 1, RealtimeSpeech.maximumChunkBytes + 2] {
      expect(try RealtimeSpeech.audio(Data(count: size))).to(throwError())
    }
  }

  func testBrokerControlPreservesTheRequestedWhisperModel() throws {
    let model = "lmd-fixtures/whisper-upload"
    let start = #"{"type":"start","model":"\#(model)","language":"en"}"#
    expect(try RealtimeSpeech.control(start, allowsLocalModels: true))
      == .startLocal(.init(model: model, language: "en"))
    expect(try RealtimeSpeech.control(start)).to(throwError())
  }

  func testTranscriptLimitCountsUTF8BytesAcrossEvents() throws {
    var transcript = RealtimeSpeech.Transcript()
    _ = try transcript.receive(.ready)
    let count = RealtimeSpeech.Transcript.maximumTextBytes / 2
    _ = try transcript.receive(.delta(String(repeating: "é", count: count)))
    expect(try transcript.receive(.delta("a"))).to(throwError())
  }

  func testUploadedAudioCommitsSegmentsWithoutAReadyEvent() throws {
    var transcript = RealtimeSpeech.Transcript(source: .upload)
    let first = try transcript.receive(.delta("First"))
    let second = try transcript.receive(.delta(" second."))
    expect(first) == ["type": "transcript.text.delta", "delta": "First"]
    expect(second) == ["type": "transcript.text.delta", "delta": " second."]
    expect(try transcript.receive(.done)) == [
      "type": "transcript.text.done", "text": "First second.",
    ]
    var rejected = RealtimeSpeech.Transcript(source: .upload)
    let failure = MediaRecognition.Failure.invalid("Invalid recording.")
    expect(try rejected.receive(.rejected(failure))).to(throwError(failure))
  }

  func testCompletedTranscriptMatchesCommittedFragmentsExactly() throws {
    var transcript = RealtimeSpeech.Transcript()
    expect(try transcript.receive(.delta("early"))).to(throwError())
    expect(try transcript.receive(.ready)) == ["type": "ready"]
    expect(try transcript.receive(.ready)).to(throwError())
    for fragment in ["One", " two", "."] {
      expect(try transcript.receive(.delta(fragment))) == [
        "type": "transcript.delta", "delta": fragment,
      ]
    }
    expect(try transcript.receive(.done)) == ["type": "transcript.done", "text": "One two."]
    expect(try transcript.receive(.delta("late"))).to(throwError())
  }
}
