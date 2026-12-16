//
//  AudioRecording.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Foundation

private let log = AppLogger.logger(category: "AudioRecording")

/// Each process opens its own private copy of an upload. The client never supplies a path.
public struct AudioRecording: Sendable {
  private let directory: URL
  public let url: URL

  public init(_ input: AudioTranscription.Input) throws {
    let manager = FileManager.default
    let mode = 0o700
    directory = manager.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    url = directory.appendingPathComponent("recording").appendingPathExtension(input.fileExtension)
    try manager.createDirectory(
      at: directory,
      withIntermediateDirectories: false,
      attributes: [.posixPermissions: mode])
    do {
      try input.audio.write(to: url, options: .withoutOverwriting)
    } catch {
      remove()
      throw error
    }
  }

  public func remove() {
    do {
      try FileManager.default.removeItem(at: directory)
    } catch {
      log.error("speech.cleanup_failed path=\(directory.path, privacy: .public)")
    }
  }

  public func open() throws -> AVAudioFile {
    let audio: AVAudioFile
    do {
      audio = try AVAudioFile(forReading: url)
    } catch {
      throw AudioTranscription.Failure.invalid("Provide an audio file that macOS can decode.")
    }
    guard audio.length > 0 else {
      throw AudioTranscription.Failure.invalid("The recording does not contain audio samples.")
    }
    return audio
  }

  static func sampleCount(frames: Int64, rate: Double) throws -> Int {
    let converted = (Double(frames) * RealtimeSpeech.sampleRate / rate).rounded(.up)
    guard rate.isFinite, rate > 0, let count = Int(exactly: converted),
      count > 0, count <= Int32.max
    else {
      throw AudioTranscription.Failure.invalid("Check the recording duration and sample rate.")
    }
    return count
  }
}
