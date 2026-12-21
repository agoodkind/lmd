//
//  AudioSpeech.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Foundation

private let log = AppLogger.logger(category: "AudioSpeech")

public struct AudioSpeech: Sendable {
  public static let bodyLimit = 65_536
  public static let model = "apple-tts"

  public enum Failure: Error {
    case invalid(String)
    case tooLarge(String)
    case unavailable
  }

  private static let inputLimit = 4_096
  private static let speeds: ClosedRange<Float> = 0.25...2
  public let modelID: String
  public let input: String
  public let voice: String
  public let speed: Float

  private struct Fields: Decodable {
    let model: String
    let input: String
    let voice: String
    let speed: Float?
    let responseFormat: String?
    let streamFormat: String?

    enum CodingKeys: String, CodingKey {
      case model, input, voice, speed
      case responseFormat = "response_format"
      case streamFormat = "stream_format"
    }
  }

  public init(body: Data, acceptsLocalModels: Bool = false) throws {
    guard body.count <= Self.bodyLimit else {
      throw Failure.tooLarge("Limit the JSON request to 64 KiB.")
    }
    let fields = try Self.decode(body)
    guard fields.model == Self.model || (acceptsLocalModels && !fields.model.isEmpty) else {
      throw Failure.invalid("Set model to \(Self.model).")
    }
    guard !fields.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      fields.input.count <= Self.inputLimit
    else {
      throw Failure.invalid("Provide 1 to 4096 characters of nonblank text in input.")
    }
    guard fields.responseFormat ?? "wav" == "wav", fields.streamFormat ?? "audio" == "audio" else {
      throw Failure.invalid("Use response_format wav and stream_format audio.")
    }
    let multiplier = fields.speed ?? 1
    guard Self.speeds.contains(multiplier) else {
      throw Failure.invalid("Set speed between 0.25 and 2.")
    }
    speed = multiplier
    modelID = fields.model
    input = fields.input
    voice = fields.voice
  }

  private struct FieldKey: CodingKey {
    let stringValue: String
    var intValue: Int? { nil }

    init(stringValue: String) {
      self.stringValue = stringValue
    }

    init?(intValue _: Int) { nil }
  }

  private static func decode(_ body: Data) throws -> Fields {
    struct CheckedFields: Decodable {
      let values: Fields

      init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: FieldKey.self)
        for key in fields.allKeys where Fields.CodingKeys(rawValue: key.stringValue) == nil {
          throw Failure.invalid(
            "Use only model, input, voice, response_format, stream_format and speed.")
        }
        values = try Fields(from: decoder)
      }
    }
    do {
      return try JSONDecoder().decode(CheckedFields.self, from: body).values
    } catch let failure as Failure {
      throw failure
    } catch {
      throw Failure.invalid("Provide model, input and voice as strings. Use a number for speed.")
    }
  }
}

// MARK: - SpeechWave

public struct SpeechWave: Sendable {
  private var samples = Data()
  private var rate: UInt32?
  private let limit: Int

  private let bytes = UInt32(MemoryLayout<Int16>.size)
  private let bits: UInt16 = 16
  private let formatSize: UInt32 = 16
  private let overhead: UInt32 = 36

  private static let maximumSize = 33_554_432

  public init() {
    self.init(limit: Self.maximumSize)
  }

  init(limit: Int) {
    self.limit = limit
  }

  package mutating func collect(_ buffer: AVAudioBuffer) throws -> Data? {
    guard let pcm = buffer as? AVAudioPCMBuffer else { throw AudioSpeech.Failure.unavailable }
    // AVSpeechSynthesizer can end a recording with a single frame or an empty buffer.
    if pcm.frameLength <= 1 { return try encoded() }
    guard pcm.format.channelCount == 1, let channel = pcm.floatChannelData else {
      throw AudioSpeech.Failure.unavailable
    }
    try append(
      UnsafeBufferPointer(start: channel.pointee, count: Int(pcm.frameLength)),
      sampleRate: pcm.format.sampleRate)
    return nil
  }

  public mutating func append(_ frames: UnsafeBufferPointer<Float>, sampleRate: Double) throws {
    guard let hertz = UInt32(exactly: sampleRate), hertz > 0, hertz <= UInt32.max / bytes,
      rate == nil || rate == hertz
    else { throw AudioSpeech.Failure.unavailable }
    guard frames.count <= (limit - samples.count) / Int(bytes) else {
      throw AudioSpeech.Failure.tooLarge(
        "The audio exceeds 32 MiB. Shorten input or increase speed.")
    }
    rate = hertz
    var pcm = [Int16]()
    pcm.reserveCapacity(frames.count)
    for frame in frames {
      guard frame.isFinite else { throw AudioSpeech.Failure.unavailable }
      pcm.append(Int16((max(-1, min(frame, 1)) * Float(Int16.max)).rounded()).littleEndian)
    }
    pcm.withUnsafeBytes { samples.append(contentsOf: $0) }
  }

  public func encoded() throws -> Data {
    guard let rate, !samples.isEmpty else { throw AudioSpeech.Failure.unavailable }
    var wave = Data("RIFF".utf8)
    let size = UInt32(samples.count)
    func write<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { wave.append(contentsOf: $0) }
    }
    write(size + overhead)
    wave.append(contentsOf: "WAVEfmt ".utf8)
    write(formatSize)
    write(UInt16(1))
    write(UInt16(1))
    write(rate)
    write(rate * bytes)
    write(UInt16(bytes))
    write(bits)
    wave.append(contentsOf: "data".utf8)
    write(size)
    wave.append(samples)
    log.debug("speech.encoded pcm_bytes=\(size, privacy: .public) hertz=\(rate, privacy: .public)")
    return wave
  }
}
