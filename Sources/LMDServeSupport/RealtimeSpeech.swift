//
//  RealtimeSpeech.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "RealtimeSpeech")

public enum RealtimeSpeech {
  public static let hostArgument = "--realtime-speech"
  public static let sampleRate = 16_000.0
  public static let whisperWindowSamples = 480_000
  public static let maximumChunkBytes = 262_144
  public static let uploadLimit = 27_262_976
  private static let maximumLanguageBytes = 64

  public enum Command: Codable, Equatable, Sendable {
    case audio(Data)
    case start(language: String?)
    case startLocal(LocalStart)
    case startWhisper(WhisperStart)
    case stop
    case upload(AudioTranscription.Input)
  }

  public struct LocalStart: Codable, Equatable, Sendable {
    public let model: String
    public let language: String?
  }

  public struct WhisperStart: Codable, Equatable, Sendable {
    public let checkpoint: WhisperCheckpoint
    public let language: String?

    public init(checkpoint: WhisperCheckpoint, language: String?) {
      self.checkpoint = checkpoint
      self.language = language
    }
  }

  public enum Event: Codable, Equatable, Sendable {
    case delta(String)
    case done
    case failure(String)
    case ready
    case rejected(MediaRecognition.Failure)
  }

  public struct Invalid: Error, Sendable {
    public let detail: String

    public init(_ detail: String) {
      self.detail = detail
    }
  }

  public struct HostFailure: Error, Sendable {
    public let detail: String
  }

  private struct Control: Decodable {
    let type: String
    let model: String?
    let language: String?
  }

  public static func control(_ json: String, allowsLocalModels: Bool = false) throws -> Command {
    let input: Control
    do {
      input = try JSONDecoder().decode(Control.self, from: Data(json.utf8))
    } catch {
      throw Invalid("Send a JSON object with a start or stop type.")
    }
    switch input.type {
    case "start":
      guard let model = input.model,
        model == AudioTranscription.model || (allowsLocalModels && !model.isEmpty)
      else {
        throw Invalid("Set model to \(AudioTranscription.model) for on-device transcription.")
      }
      if let language = input.language {
        guard !language.isEmpty, language.utf8.count <= maximumLanguageBytes,
          language.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "-_".contains($0)) })
        else { throw Invalid("Use a language identifier such as en-US.") }
      }
      log.debug("speech.start_requested")
      if model == AudioTranscription.model { return .start(language: input.language) }
      return .startLocal(LocalStart(model: model, language: input.language))
    case "stop":
      return .stop
    default:
      throw Invalid("Send start before audio and stop to finish the transcript.")
    }
  }

  public static func audio(_ data: Data) throws -> Command {
    guard !data.isEmpty, data.count <= maximumChunkBytes,
      data.count.isMultiple(of: MemoryLayout<Int16>.size)
    else { throw Invalid("Send 16 kHz mono PCM16 samples in chunks of up to 256 KiB.") }
    return .audio(data)
  }

  public struct Transcript: Sendable {
    static let maximumTextBytes = 1_048_576
    private var text = ""

    public enum Source: Sendable {
      case live
      case upload
    }

    private let prefix: String
    private var ready: Bool
    public private(set) var finished = false

    public init(source: Source = .live) {
      prefix = source == .live ? "transcript" : "transcript.text"
      ready = source == .upload
      log.debug("transcript.created")
    }

    public mutating func receive(_ event: Event) throws -> [String: String] {
      guard !finished else { throw Invalid("The transcription session has ended.") }
      switch event {
      case .ready where !ready:
        ready = true
        return ["type": "ready"]
      case .delta(let fragment) where ready && !fragment.isEmpty:
        guard fragment.utf8.count <= Self.maximumTextBytes - text.utf8.count else {
          throw Invalid("End the transcription session before the text exceeds 1 MiB.")
        }
        text.append(fragment)
        return ["type": "\(prefix).delta", "delta": fragment]
      case .done where ready:
        finished = true
        return ["type": "\(prefix).done", "text": text]
      case .rejected(let failure):
        finished = true
        throw failure
      case .failure(let detail):
        finished = true
        throw HostFailure(detail: detail)
      default:
        throw Invalid("The transcription host returned an unexpected event.")
      }
    }
  }
}
