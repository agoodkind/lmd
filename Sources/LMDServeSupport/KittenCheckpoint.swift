//
//  KittenCheckpoint.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXAudioTTS
import SwiftLMCore

private let log = AppLogger.logger(category: "KittenCheckpoint")

public struct KittenCheckpoint: Sendable {
  public struct Request: Codable, Sendable {
    public let directory: URL
    public let resources: URL
    public let input: String
    public let voice: String
    public let speed: Float
    public let maximumFrames: Int
  }

  public let request: Request
  public let modelID: String
  public let reservation: Int64

  private typealias Failure = AudioSpeech.Failure

  public static func matches(_ model: ModelDescriptor, roots: [String]) throws -> Bool {
    let assets = try Assets(model, roots: roots)
    let maximumConfigBytes = 65_536
    do {
      let reader = try FileHandle(forReadingFrom: assets.config)
      guard let data = try reader.read(upToCount: maximumConfigBytes + 1),
        data.count <= maximumConfigBytes
      else { throw Failure.invalid("Check the size of the speech configuration.") }
      return try JSONDecoder().decode(Declaration.self, from: data).modelType == "kitten_tts"
    } catch let failure as Failure {
      throw failure
    } catch {
      log.debug("speech.invalid_synthesis_configuration")
      throw Failure.invalid("Use an installed local speech synthesis checkpoint.")
    }
  }

  public init(model: ModelDescriptor, roots: [String], speech: AudioSpeech) throws {
    let assets = try Assets(model, roots: roots)
    let checkpoint = try assets.checkpoint()
    let pronunciation = try KokoroCheckpoint.englishPronunciation(
      in: assets.directory, roots: roots)
    let specialTokens = 2
    let maximumWordLength = pronunciation.positions - specialTokens
    guard
      speech.input.split(whereSeparator: \.isWhitespace).allSatisfy({ word in
        word.folding(options: .diacriticInsensitive, locale: nil).count <= maximumWordLength
      })
    else {
      throw Failure.invalid("Shorten words that exceed the local pronunciation model context.")
    }
    let frames = KittenTTSLocalCheckpoint.maximumFrames
    do {
      let voice = try checkpoint.resolveVoice(speech.voice)
      let rate = speech.speed * (checkpoint.config.speedPriors?[voice] ?? 1)
      guard rate.isFinite, rate > 0 else {
        throw Failure.invalid("Check the Kitten speed for the selected voice.")
      }
      request = Request(
        directory: assets.directory,
        resources: pronunciation.resources,
        input: speech.input,
        voice: speech.voice,
        speed: speech.speed,
        maximumFrames: frames)
      reservation = try checkpoint.reservationBytes(
        maximumFrames: frames,
        pronunciationBytes: pronunciation.bytes,
        pronunciationPositions: pronunciation.positions)
    } catch let failure as Failure {
      throw failure
    } catch {
      log.debug(
        "speech.kitten_admission_rejected kind=\(String(reflecting: type(of: error)), privacy: .public)"
      )
      throw Failure.invalid("Choose a valid Kitten voice and compatible local model.")
    }
    modelID = model.slug ?? model.id
  }

  public static func voices(for model: ModelDescriptor, roots: [String]) throws -> [String] {
    let assets = try Assets(model, roots: roots)
    let checkpoint = try assets.checkpoint()
    _ = try KokoroCheckpoint.englishPronunciation(in: assets.directory, roots: roots)
    let aliases = checkpoint.config.voiceAliases ?? [:]
    let candidates = Set(checkpoint.voiceIDs).union(aliases.keys)
    let installed = candidates.filter { name in
      let canonical = aliases[name] ?? name
      let speed = checkpoint.config.speedPriors?[canonical] ?? 1
      return checkpoint.voiceIDs.contains(canonical) && speed.isFinite && speed > 0
    }
    return installed.sorted()
  }

  private struct Declaration: Decodable {
    let modelType: String?

    enum CodingKeys: String, CodingKey { case modelType = "model_type" }
  }

  private struct Assets {
    let directory: URL
    let config: URL
    let roots: [[String]]

    init(_ model: ModelDescriptor, roots: [String]) throws {
      try Task.checkCancellation()
      directory = URL(fileURLWithPath: model.path, isDirectory: true).resolvingSymlinksInPath()
      config = directory.appendingPathComponent("config.json")
      self.roots = roots.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().pathComponents }
      try verify(directory)
      try verify(config)
    }

    func checkpoint() throws -> KittenTTSLocalCheckpoint {
      let bundle = directory.appendingPathComponent("voices.safetensors")
      try verify(bundle)
      let preferred = directory.appendingPathComponent("model.safetensors")
      if FileManager.default.fileExists(atPath: preferred.path) {
        try verify(preferred)
      } else {
        let files = try FileManager.default.contentsOfDirectory(
          at: directory, includingPropertiesForKeys: nil)
        for file in files where file.pathExtension == "safetensors" {
          try verify(file)
        }
      }
      do {
        return try KittenTTSLocalCheckpoint(directory: directory)
      } catch is CancellationError {
        throw CancellationError()
      } catch {
        log.debug(
          "speech.invalid_kitten_checkpoint kind=\(String(reflecting: type(of: error)), privacy: .public)"
        )
        throw Failure.invalid(
          "Choose a local Kitten checkpoint with compatible weights and packed voices.")
      }
    }

    private func verify(_ file: URL) throws {
      let path = file.resolvingSymlinksInPath().pathComponents
      guard roots.contains(where: { path.count > $0.count && path.starts(with: $0) }) else {
        throw Failure.invalid("Install speech assets under a configured model root.")
      }
    }
  }
}
