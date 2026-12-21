//
//  OpenAIDecisionAudioTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon
import Nimble
import XCTest

@testable import LMDServeSupport

final class OpenAIDecisionAudioTests: XCTestCase {
  private let audio = #"{"type":"input_audio","input_audio":{"format":"wav","data":"YQ=="}}"#

  func testForwardsOneAudioClipWithOptionalText() throws {
    let audioOnly = try fields([audio])
    expect(audioOnly["audio"]) == .string("data:audio/wav;base64,YQ==")
    expect(audioOnly["state"]) == nil
    let withText = try fields([audio, #"{"type":"input_text","text":"Check the recording."}"#])
    expect(withText["audio"]) == audioOnly["audio"]
    expect(withText["state"]) == .string("Check the recording.")
  }

  func testRejectsRepeatedAudioAndMixedMedia() {
    let image = #"{"type":"input_image","image_url":"data:image/png;base64,YQ=="}"#
    for input in [[audio, audio], [audio, image], [image, audio]] {
      expect(try self.fields(input)).to(throwError())
    }
  }

  func testForwardsSupportedAudioFormatsWithMatchingMediaTypes() throws {
    for (format, mediaType) in [
      ("mp3", "audio/mpeg"), ("flac", "audio/flac"), ("m4a", "audio/mp4"),
    ] {
      let clip = audio.replacingOccurrences(of: #""wav""#, with: "\"\(format)\"")
      expect(try self.fields([clip])["audio"]) == .string("data:\(mediaType);base64,YQ==")
    }
  }

  private func fields(_ input: [String]) throws -> [String: JSONValue] {
    let parts = input.joined(separator: ",")
    let request = """
      {"model":"omni","input":[{"role":"user","content":[\(parts)]}],
       "questions":[{"name":"clear","type":"predicate","instructions":"Is the recording clear?"}]}
      """
    let body = try OpenAIDecisions(Data(request.utf8)).systemBody
    return try JSONDecoder().decode([String: JSONValue].self, from: body)
  }
}
