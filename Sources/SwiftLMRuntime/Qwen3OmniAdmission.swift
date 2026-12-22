//
//  Qwen3OmniAdmission.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXVLM

private let log = AppLogger.logger(category: "Qwen3OmniAdmission")

struct Qwen3OmniAdmission: ChatMemoryEstimate.IndexedText, ChatMemoryEstimate.IndexedMedia {
  typealias Limits = ChatMemoryEstimate.Limits

  private enum Workspace {
    static let residualRows: Int64 = 8
    static let gatedProjections: Int64 = 3
    static let audioConvolutionStride: Int64 = 8
    static let audioChunkFrames: Int64 = 100
    static let spectrumComponents: Int64 = 2
  }

  static let imageChannels = 3

  struct Audio: Decodable {
    let dModel: Int
    let encoderAttentionHeads: Int
    let encoderFfnDim: Int
    let numMelBins: Int
    let downsampleHiddenSize: Int
    let nWindowInfer: Int

    enum CodingKeys: String, CodingKey {
      case dModel = "d_model"
      case encoderAttentionHeads = "encoder_attention_heads"
      case encoderFfnDim = "encoder_ffn_dim"
      case numMelBins = "num_mel_bins"
      case downsampleHiddenSize = "downsample_hidden_size"
      case nWindowInfer = "n_window_infer"
    }
  }

  struct Processor: Decodable {
    let samplingRate: Int
    let chunkLength: Int
    let fftSize: Int
    let hopLength: Int
    let imageProcessor: Qwen3VLProcessorConfiguration

    enum CodingKeys: String, CodingKey {
      case samplingRate = "sampling_rate"
      case chunkLength = "chunk_length"
      case fftSize = "n_fft"
      case hopLength = "hop_length"
      case imageProcessor = "image_processor"
    }
  }

  let text: Qwen3VLMoEConfiguration.TextConfiguration
  let vision: Qwen3VLMoEConfiguration.VisionConfiguration
  let audio: Audio
  let processor: Processor
  let loadBytes: Int64

  private struct Checkpoint: Decodable {
    let model: Qwen3VLMoEConfiguration
    let audio: Audio

    enum Envelope: String, CodingKey { case thinker = "thinker_config" }
    enum Thinker: String, CodingKey { case audio = "audio_config" }

    init(from decoder: Decoder) throws {
      let envelope = try decoder.container(keyedBy: Envelope.self)
      let thinker = try envelope.superDecoder(forKey: .thinker)
      model = try Qwen3VLMoEConfiguration(from: thinker)
      audio = try thinker.container(keyedBy: Thinker.self).decode(Audio.self, forKey: .audio)
    }
  }

  static func videoEstimate(configuration: Data, directory: URL) throws -> ChatMemoryEstimate? {
    struct Family: Decodable { let modelType: String? }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let family = try decoder.decode(Family.self, from: configuration)
    guard family.modelType == Qwen3OmniChatAdmission.modelType else { return nil }
    let omni = try inspect(configuration: configuration, directory: directory)
    return try ChatMemoryEstimate.estimateIndexedText(
      omni,
      modelBytes: omni.loadBytes,
      context: nil,
      options: nil,
      padding: nil,
      media: omni,
      video: true)
  }

  static func inspect(configuration: Data, directory: URL) throws -> Self {
    _ = try Qwen3OmniChatAdmission.inspect(directory, configuration: configuration)
    let decoder = JSONDecoder()
    decoder.allowsJSON5 = true
    let checkpoint = try decoder.decode(Checkpoint.self, from: configuration)
    let processorSettings = try decoder.decode(
      Processor.self,
      from: Data(contentsOf: directory.appendingPathComponent("preprocessor_config.json")))
    let sizes = try Array(ChatMemoryEstimate.safetensorSizes(in: directory).values)
    let payload = try sizes.reduce(0) { try ChatMemoryEstimate.sum($0, $1) }
    let padding = try ChatMemoryEstimate.allocatorPadding(
      sizes, pageSize: Int64(getpagesize()))
    // Expert stacking can retain both the source and destination allocations.
    let loadReservation = try ChatMemoryEstimate.product(
      Limits.pair, ChatMemoryEstimate.sum(payload, padding))
    return Self(
      text: checkpoint.model.textConfiguration,
      vision: checkpoint.model.visionConfiguration,
      audio: checkpoint.audio,
      processor: processorSettings,
      loadBytes: loadReservation)
  }

  var limit: Int { text.maxPositionEmbeddings }
  var vocabulary: Int { text.vocabSize }
  var bytes: Int64 { Limits.floatBytes }
  var uncertain: Bool { true }

  func cacheBytes(_ tokens: Int64, step _: Int64) throws -> Int64 {
    let head = try product(Int64(text.headDim), Limits.pair, bytes)
    return try product(Int64(text.numHiddenLayers), tokens, Int64(text.numKeyValueHeads), head)
  }

  func workspace(tokens: Int64, rows: Int64) throws -> Int64 {
    let hidden = try product(rows, Int64(text.hiddenSize), Workspace.residualRows)
    let expertWidth = try product(Int64(text.numExpertsPerTok), Int64(text.moeIntermediateSize))
    let expert = try product(rows, expertWidth, Workspace.gatedProjections)
    let dense = try product(rows, Int64(text.intermediateSize), Workspace.gatedProjections)
    let scores =
      try Limits.FusedHeadWidth(rawValue: Int64(text.headDim)) == nil
      ? product(rows, tokens, Int64(text.numAttentionHeads)) : 0
    return try product(sum(hidden, max(expert, dense), scores, Int64(vocabulary)), bytes)
  }

  func pixelBytes(tokens: Int64) throws -> Int64 {
    let samples = try product(Int64(processor.chunkLength), Int64(processor.samplingRate))
    let frames = samples / Int64(processor.hopLength)
    // The processor can pad every audio clip to the length of the longest clip.
    let paddedAudio = try product(tokens, frames, sum(Int64(audio.numMelBins), 1), bytes)
    return try sum(paddedAudio, imageBytes(tokens))
  }

  func workspace(tokens: Int64, video: Bool) throws -> Int64 {
    let samples = try product(Int64(processor.chunkLength), Int64(processor.samplingRate))
    let frames = samples / Int64(processor.hopLength)
    let spectrum = try product(frames, Int64(processor.fftSize), Workspace.spectrumComponents)
    let audioFrames = try product(tokens, Workspace.audioConvolutionStride)
    let convolution = try product(
      audioFrames, Int64(audio.numMelBins), Int64(audio.downsampleHiddenSize))
    let width = max(Int64(audio.dModel), Int64(audio.encoderFfnDim))
    let rows = try product(tokens, width, Workspace.residualRows)
    let chunkTokens = (Workspace.audioChunkFrames - 1) / Workspace.audioConvolutionStride + 1
    let window = try product(chunkTokens, Int64(audio.nWindowInfer) / Workspace.audioChunkFrames)
    let attention = try product(tokens, min(tokens, window), Int64(audio.encoderAttentionHeads))
    // Images use the complete text sequence for DeepStack and interleaved rotary positions.
    let imageText = try workspace(tokens: tokens, rows: tokens)
    let audioWorkspace = try product(sum(samples, spectrum, convolution, rows, attention), bytes)
    // Decoded frames coexist with normalized pixels and any separate audio features.
    let decoded = try video ? imageBytes(tokens) : 0
    let reservation = try sum(
      pixelBytes(tokens: tokens), audioWorkspace, imageWorkspace(tokens), imageText, decoded)
    log.debug("qwen3_omni.workspace bytes=\(reservation, privacy: .public)")
    return reservation
  }

  private func imageBytes(_ tokens: Int64) throws -> Int64 {
    let patchSide = try product(Int64(vision.spatialMergeSize), Int64(vision.patchSize))
    let pixels = try product(patchSide, patchSide, Int64(vision.temporalPatchSize))
    return try product(tokens, pixels, Int64(Self.imageChannels), bytes)
  }

  private func imageWorkspace(_ tokens: Int64) throws -> Int64 {
    let image = processor.imageProcessor
    let mergeArea = try product(Int64(vision.spatialMergeSize), Int64(vision.spatialMergeSize))
    let patchArea = try product(Int64(vision.patchSize), Int64(vision.patchSize))
    let allPatches = try product(tokens, mergeArea)
    let imagePatches = min(allPatches, Int64(image.maxPixels) / patchArea)
    let heads = Int64(vision.numHeads)
    let head = Int64(vision.hiddenSize) / heads
    let attention =
      try Limits.FusedHeadWidth(rawValue: head) == nil
      ? product(allPatches, imagePatches, heads) : 0
    let width = Int64(max(vision.hiddenSize, vision.intermediateSize))
    let rows = try product(allPatches, width, Workspace.residualRows)
    let deepStack = try product(
      tokens, Int64(text.hiddenSize), Int64(vision.deepstackVisualIndexes.count) + 1)
    return try product(sum(attention, rows, deepStack), bytes)
  }

  private func product(_ factors: Int64...) throws -> Int64 {
    try factors.reduce(1) { try ChatMemoryEstimate.product($0, $1) }
  }

  private func sum(_ parts: Int64...) throws -> Int64 {
    try parts.reduce(0) { try ChatMemoryEstimate.sum($0, $1) }
  }
}
