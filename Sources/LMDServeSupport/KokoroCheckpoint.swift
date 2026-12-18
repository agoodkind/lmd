//
//  KokoroCheckpoint.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "KokoroCheckpoint")

public struct KokoroCheckpoint: Sendable {
  public struct Request: Codable, Sendable {
    public let directory: URL
    public let resources: URL
    public let input: String
    public let voice: String
    public let language: String
    public let speed: Float
    public let maximumFrames: Int

    package init(
      directory: URL,
      resources: URL,
      input: String,
      voice: String,
      language: String,
      speed: Float,
      maximumFrames: Int
    ) {
      self.directory = directory
      self.resources = resources
      self.input = input
      self.voice = voice
      self.language = language
      self.speed = speed
      self.maximumFrames = maximumFrames
    }
  }

  public struct Voice: Encodable, Equatable, Sendable {
    public let id: String
    public let name: String
    public let language: String
  }

  public let request: Request
  public let modelID: String
  public let reservation: Int64

  private typealias Failure = AudioSpeech.Failure

  private static let frameLimit = 1_200
  private static let maximumAssetBytes = 1_073_741_824
  private static let maximumConfigBytes = 65_536
  private static let maximumPronunciationAssetBytes = 8_388_608
  private static let maximumVoiceBytes = 1_048_576
  private static let maxGraphemePositions = 64
  private static let specialTokens = 2
  private static let checkpointFiles = [
    "us_gold.json", "us_silver.json", "us_bart_config.json", "us_bart.safetensors",
  ]

  public init(model: ModelDescriptor, roots: [String], speech: AudioSpeech) throws {
    let location = try Location(model: model, roots: roots)
    let selected = try Self.voice(speech.voice)
    let voiceFile = location.voices.appendingPathComponent(selected.id + ".safetensors")
    let voiceBytes = try location.size(voiceFile, limit: Self.maximumVoiceBytes)
    let accent = selected.language == "en-GB" ? "gb" : "us"
    let fallback = try location.pronunciation(accent: accent)
    let input = speech.input
    let maximumWordLength = fallback.positions - Self.specialTokens
    guard
      input.split(whereSeparator: \.isWhitespace).allSatisfy({ word in
        word.folding(options: .diacriticInsensitive, locale: nil).count <= maximumWordLength
      })
    else {
      throw Failure.invalid("Shorten words that exceed the local pronunciation model context.")
    }
    request = Request(
      directory: location.directory,
      resources: location.resources,
      input: input,
      voice: selected.id,
      language: selected.language,
      speed: speech.speed,
      maximumFrames: Self.frameLimit)
    reservation = try Self.reservation(
      metadata: location.metadata,
      weightBytes: location.weightBytes + voiceBytes,
      pronunciationBytes: fallback.bytes,
      frames: Self.frameLimit)
    modelID = model.slug ?? model.id
  }

  public static func voices(for model: ModelDescriptor, roots: [String]) throws -> [Voice] {
    let location = try Location(model: model, roots: roots)
    let urls = try FileManager.default.contentsOfDirectory(
      at: location.voices, includingPropertiesForKeys: nil)
    let candidates = urls.filter { $0.pathExtension == "safetensors" }
    let installed = try candidates.compactMap { file -> Voice? in
      let id = file.deletingPathExtension().lastPathComponent
      let entry: Voice
      do {
        entry = try voice(id)
      } catch {
        return nil
      }
      _ = try location.size(file, limit: maximumVoiceBytes)
      return entry
    }
    return installed.sorted { $0.id < $1.id }
  }

  private static func voice(_ id: String) throws -> Voice {
    let prefixLength = 3
    let voiceLimit = 64
    let letters = UInt8(ascii: "a")...UInt8(ascii: "z")
    let digits = UInt8(ascii: "0")...UInt8(ascii: "9")
    let underscore = UInt8(ascii: "_")
    let hyphen = UInt8(ascii: "-")
    let prefix = String(id.prefix(prefixLength))
    guard ((prefixLength + 1)...voiceLimit).contains(id.utf8.count),
      id.utf8.allSatisfy({ byte in
        letters.contains(byte) || digits.contains(byte) || byte == underscore || byte == hyphen
      }),
      ["af_", "am_", "bf_", "bm_"].contains(prefix)
    else { throw Failure.invalid("Choose an installed English Kokoro voice.") }
    let language = prefix.first == "b" ? "en-GB" : "en-US"
    return Voice(id: id, name: id, language: language)
  }
}

// MARK: - KokoroCheckpoint

extension KokoroCheckpoint {
  struct PronunciationAssets {
    let resources: URL
    let positions: Int
    let bytes: Int64
  }

  static func englishPronunciation(
    in directory: URL, roots: [String]
  ) throws -> PronunciationAssets {
    let resources = directory.appendingPathComponent("g2p", isDirectory: true)
    let allowed = roots.map { URL(fileURLWithPath: $0).resolvingSymlinksInPath().pathComponents }
    let metadata = try Location.pronunciation(accent: "us", resources: resources, roots: allowed)
    return PronunciationAssets(
      resources: resources, positions: metadata.positions, bytes: metadata.bytes)
  }

  struct Metadata: Decodable {
    let modelType: String
    let hiddenDim: Int
    let plbert: BERT
    let istftnet: Decoder
    let quantization: Quantization?
    let quantizationConfig: Quantization?

    struct Quantization: Decodable { let bits: Int }
    struct BERT: Decodable {
      let numHiddenLayers: Int
      let numAttentionHeads: Int
      let maxPositionEmbeddings: Int
    }
    struct Decoder: Decodable {
      let upsampleInitialChannel: Int
      let upsampleRates: [Int]
      let genIstftHopSize: Int
    }
  }

  private struct G2P: Decodable {
    let maxPositionEmbeddings: Int
    let dModel: Int
    let encoderLayers: Int
    let decoderLayers: Int
  }

  private struct Location {
    let directory: URL
    let resources: URL
    let voices: URL
    let roots: [[String]]
    let metadata: Metadata
    let weightBytes: Int64

    init(model: ModelDescriptor, roots: [String]) throws {
      let allowed = roots.map { root in
        URL(fileURLWithPath: root).resolvingSymlinksInPath().pathComponents
      }
      let folder = URL(fileURLWithPath: model.path, isDirectory: true).resolvingSymlinksInPath()
      try Self.verify(folder, under: allowed)
      let config = folder.appendingPathComponent("config.json")
      _ = try Self.size(config, under: allowed, limit: maximumConfigBytes)
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      do {
        metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: config))
      } catch {
        log.debug("speech.invalid_kokoro_metadata")
        throw Failure.invalid("Choose a local Kokoro v1 checkpoint.")
      }
      guard metadata.modelType == "kokoro" else {
        throw Failure.invalid("Choose a local Kokoro v1 checkpoint.")
      }
      let monolithic = folder.appendingPathComponent("model.safetensors")
      let files = FileManager.default
      let weights: [URL]
      if files.fileExists(atPath: monolithic.path) {
        weights = [monolithic]
      } else {
        weights = try files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
          .filter { $0.pathExtension == "safetensors" && !$0.lastPathComponent.contains("voices") }
      }
      weightBytes = try Self.total(weights, under: allowed)
      guard weightBytes > 0 else { throw Failure.invalid("Install the Kokoro model weights.") }
      directory = folder
      resources = folder.appendingPathComponent("g2p", isDirectory: true)
      voices = folder.appendingPathComponent("voices", isDirectory: true)
      try Self.verify(resources, under: allowed)
      try Self.verify(voices, under: allowed)
      self.roots = allowed
    }

    func pronunciation(accent: String) throws -> (positions: Int, bytes: Int64) {
      try Self.pronunciation(accent: accent, resources: resources, roots: roots)
    }

    static func pronunciation(
      accent: String, resources: URL, roots: [[String]]
    ) throws -> (positions: Int, bytes: Int64) {
      let files = FileManager.default
      var names = checkpointFiles
      if accent == "gb" {
        let optional = [
          "gb_gold.json", "gb_silver.json", "gb_bart_config.json", "gb_bart.safetensors",
        ]
        names += optional.filter { name in
          files.fileExists(atPath: resources.appendingPathComponent(name).path)
        }
        guard names.contains("gb_bart_config.json") == names.contains("gb_bart.safetensors") else {
          throw Failure.invalid(
            "Install both British English pronunciation model files or omit both.")
        }
      }
      let config =
        names.contains("gb_bart_config.json") ? "gb_bart_config.json" : "us_bart_config.json"
      let url = resources.appendingPathComponent(config)
      _ = try size(url, under: roots, limit: maximumConfigBytes)
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let settings = try decoder.decode(G2P.self, from: Data(contentsOf: url))
      let compactWidth = 128
      guard settings.maxPositionEmbeddings == maxGraphemePositions,
        settings.dModel == compactWidth, settings.encoderLayers == 1, settings.decoderLayers == 1
      else { throw Failure.invalid("Install the compact English Kokoro pronunciation model.") }
      let assets = names.map { resources.appendingPathComponent($0) }
      let bytes = try Self.total(assets, under: roots, fileLimit: maximumPronunciationAssetBytes)
      return (settings.maxPositionEmbeddings, bytes)
    }

    func size(_ url: URL, limit: Int) throws -> Int64 {
      try Self.size(url, under: roots, limit: limit)
    }

    private static func verify(_ url: URL, under roots: [[String]]) throws {
      let path = url.resolvingSymlinksInPath().pathComponents
      guard roots.contains(where: { path.count > $0.count && path.starts(with: $0) }) else {
        throw Failure.invalid(
          "Install Kokoro weights, voices and pronunciation assets in a model root.")
      }
    }

    private static func size(_ url: URL, under roots: [[String]], limit: Int) throws -> Int64 {
      try verify(url, under: roots)
      let resolved = url.resolvingSymlinksInPath()
      let values: URLResourceValues
      do {
        values = try resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      } catch {
        throw Failure.invalid("Install the local Kokoro asset \(url.lastPathComponent).")
      }
      guard values.isRegularFile == true, let bytes = values.fileSize,
        bytes > 0, bytes <= limit
      else { throw Failure.invalid("Install the local Kokoro asset \(url.lastPathComponent).") }
      return Int64(bytes)
    }

    private static func total(
      _ files: [URL], under roots: [[String]], fileLimit: Int = maximumAssetBytes
    ) throws -> Int64 {
      var total: Int64 = 0
      for file in files {
        let bytes = try size(file, under: roots, limit: fileLimit)
        guard bytes <= Int64(maximumAssetBytes) - total else {
          throw Failure.invalid("This Kokoro checkpoint exceeds the supported asset size.")
        }
        total += bytes
      }
      return total
    }
  }

  static func reservation(
    metadata: Metadata, weightBytes: Int64, pronunciationBytes: Int64, frames: Int
  ) throws -> Int64 {
    let bert = metadata.plbert
    let decoder = metadata.istftnet
    let halfBits = 16
    let hiddenRange = 2...512
    let positionRange = 1...512
    let encoderCountRange = 1...12
    let channelRange = 4...512
    let firstUpsampleRate = 10
    let secondUpsampleRate = 6
    let rates = [firstUpsampleRate, secondUpsampleRate]
    let hop = 5
    let packedBits = 2...6
    let bits = metadata.quantization?.bits ?? metadata.quantizationConfig?.bits ?? halfBits
    guard weightBytes > 0, pronunciationBytes > 0, (1...frameLimit).contains(frames),
      hiddenRange.contains(metadata.hiddenDim),
      positionRange.contains(bert.maxPositionEmbeddings),
      encoderCountRange.contains(bert.numHiddenLayers),
      encoderCountRange.contains(bert.numAttentionHeads),
      channelRange.contains(decoder.upsampleInitialChannel),
      decoder.upsampleRates == rates, decoder.genIstftHopSize == hop,
      packedBits.contains(bits) || bits == UInt8.bitWidth || bits == halfBits
    else { throw Failure.invalid("Check local Kokoro dimensions and weights.") }
    let float = Int128(MemoryLayout<Float>.stride)
    let floatBits = float * Int128(UInt8.bitWidth)
    let weights = Int128(weightBytes)
    let expanded = (weights * floatBits + Int128(bits) - 1) / Int128(bits)
    let copies: Int128 = 2
    let persistent = weights + copies * expanded
    // The fallback encoder processes at most 64 positions per word. Budget its loaded
    // tensors and transient projections without assuming reusable activations.
    let pronunciation = copies * Int128(maxGraphemePositions) * Int128(pronunciationBytes)
    let positions = Int128(bert.maxPositionEmbeddings)
    let attention =
      Int128(bert.numHiddenLayers) * Int128(bert.numAttentionHeads) * positions * positions
    let width = Int128(decoder.upsampleInitialChannel)
    let firstStage = Int128(decoder.upsampleRates[0])
    let secondStage = firstStage * Int128(decoder.upsampleRates[1])
    let samples = Int128(frames) * copies
    let spectral = secondStage * Int128(decoder.genIstftHopSize)
    // A predictor frame expands to two vocoder rows. Budget the live outputs of the
    // convolution, normalization, activation and skip operations across both stages.
    let residualBuffers: Int128 = 128
    let stackBuffers: Int128 = 64
    let waveformBuffers: Int128 = 32
    let secondStageChannels = width / (copies * copies)
    let stageCells = samples * (firstStage * (width / copies) + secondStage * secondStageChannels)
    let waveformCells = samples * spectral * waveformBuffers
    let stackCells = samples * max(width, Int128(metadata.hiddenDim)) * stackBuffers
    let bytes =
      persistent + pronunciation
      + float * (attention + stageCells * residualBuffers + waveformCells + stackCells)
    guard let total = Int64(exactly: bytes) else {
      throw Failure.invalid("The Kokoro checkpoint exceeds the supported memory reservation.")
    }
    return total
  }
}
