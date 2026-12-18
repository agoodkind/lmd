//
//  MediaRecognition.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "MediaRecognition")

public enum MediaRecognition {
  public static let hostArgument = "--recognize-media"

  public enum Request: Codable, Sendable {
    case documents(InlinePDF.Input)
    case images([Data])
    case kittenSynthesis(KittenCheckpoint.Request)
    case recording(AudioTranscription.Input)
    case synthesis(KokoroCheckpoint.Request)

    public var isSynthesis: Bool {
      switch self {
      case .kittenSynthesis, .synthesis: return true
      case .documents, .images, .recording: return false
      }
    }
  }

  public enum Reply: Codable, Sendable {
    case diarized(SpeakerTranscript)
    case pages([[InlinePDF.Page]])
    case rejected(Failure)
    case text(String)
    case wave(Data)
  }

  public enum Failure: Error, Equatable, Codable {
    case invalid(String)
    case tooLarge
    case unavailable(String)
  }

  public static func decodeReply(_ data: Data) throws -> String {
    switch try PropertyListDecoder().decode(Reply.self, from: data) {
    case .diarized, .pages, .wave:
      throw Failure.unavailable("Expected a plain text recognition result.")
    case .text(let text):
      return text
    case .rejected(let failure):
      log.debug("recognition.rejected")
      throw failure
    }
  }
}
