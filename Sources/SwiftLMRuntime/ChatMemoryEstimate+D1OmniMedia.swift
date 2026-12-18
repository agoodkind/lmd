//
//  ChatMemoryEstimate+D1OmniMedia.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXVLM

private let log = AppLogger.logger(category: "D1OmniMediaMemory")

extension ChatMemoryEstimate {
  struct D1OmniMediaBudget {
    // SwiftLM caps decoded images before sending them to the encoder.
    static let imageCount: Int64 = 4
    static let sourcePixels: Int64 = 16_777_216
    // LFM2VLImageSettings.d1Omni uses one thumbnail and up to ten local views.
    static let views: Int64 = 11
    static let patches: Int64 = 1_024
    static let patchSide: Int64 = 16
    static let mergedPatches: Int64 = 256

    let vision: LFM2VLConfiguration.VisionConfiguration
    let projector: Int64
    let width: Int64
    let audio: D1OmniAudioBudget

    init(_ model: D1OmniMetadata, width: Int64) throws {
      let defaultProjector: Int64 = 2_048
      let rgbChannels = 3
      vision = model.vision
      projector = model.projectorWidth ?? defaultProjector
      self.width = width
      audio = model.audio ?? D1OmniAudioBudget()
      guard vision.hiddenSize > 0, vision.intermediateSize > 0, vision.numHiddenLayers > 0,
        vision.numAttentionHeads > 0, vision.hiddenSize.isMultiple(of: vision.numAttentionHeads),
        vision.patchSize == Self.patchSide, vision.numChannels == rgbChannels, projector > 0
      else {
        throw EstimationError.invalid("Match the D1 Omni SigLIP tower and projector dimensions.")
      }
      try audio.validate()
    }

    var imagePrefixPositions: Int64 { Self.imageCount * Self.views * Self.mergedPatches }
    var audioPrefixPositions: Int64 { D1OmniAudioBudget.prefixPositions }
    var prefixPositions: Int64 { max(imagePrefixPositions, audioPrefixPositions) }

    func audioWorkspace() throws -> Int64 { try audio.workspace(width: width) }

    func imageWorkspace(_ budget: D1Budget) throws -> Int64 {
      let scalar = Limits.floatBytes
      let hidden = Int64(vision.hiddenSize)
      let heads = Int64(vision.numAttentionHeads)
      let patchPlanes = try product(Self.patchSide, Self.patchSide, Int64(vision.numChannels))
      let patchCount = try product(Self.views, Self.patches)
      let pixelTensors = try product(patchCount, patchPlanes, scalar)
      // One source is decoded at a time. Allow simultaneous upright RGBA and resized RGBA.
      let maximumEncoded: Int64 = 52_428_800
      let rgbaBytes: Int64 = 4
      let source = try sum(product(Self.sourcePixels, rgbaBytes, Limits.pair), maximumEncoded)
      let encoder = try budget.layerWork(
        hidden: hidden,
        intermediate: Int64(vision.intermediateSize),
        queries: hidden,
        rows: patchCount)
      let viewScores = try budget.attentionWork(
        heads: heads, dimension: hidden / heads, queries: Self.patches, keys: Self.patches)
      let attention = try product(Self.views, viewScores)
      let tower = try product(Int64(vision.numHiddenLayers), sum(encoder, attention))
      let rows = try product(Self.views, Self.mergedPatches)
      let unshuffleArea: Int64 = 4
      let projectionWidth = try sum(
        product(unshuffleArea, hidden), product(Limits.pair, projector), width)
      let projection = try product(rows, projectionWidth, scalar)
      // The encoder evaluates each image before reading the next. Concatenation can retain
      // both the individual prefixes and the output.
      let prefixes = try product(Limits.pair, imagePrefixPositions, width, scalar)
      let bytes = try sum(source, pixelTensors, tower, projection, prefixes)
      log.debug("decision.omni_image_workspace bytes=\(bytes, privacy: .public)")
      return bytes
    }
  }

  struct D1OmniAudioBudget: Decodable {
    private static let samples: Int64 = 480_000
    private static let hop: Int64 = 160
    private static let fft: Int64 = 512
    private static let subsampling: Int64 = 8
    static let prefixPositions = samples / hop / subsampling

    enum Defaults {
      static let features: Int64 = 128
      static let layers: Int64 = 17
      static let modelWidth: Int64 = 512
      static let channels: Int64 = 256
      static let expansion: Int64 = 4
      static let heads: Int64 = 8
      static let kernel: Int64 = 9
      static let residualWidth: Int64 = 512
    }

    var features: Int64?
    var layers: Int64?
    var modelWidth: Int64?
    var channels: Int64?
    var expansion: Int64?
    var heads: Int64?
    var kernel: Int64?
    var residualWidth: Int64?

    enum CodingKeys: String, CodingKey {
      case features = "feat_in"
      case layers = "n_layers"
      case modelWidth = "d_model"
      case channels = "subsampling_conv_channels"
      case expansion = "ff_expansion_factor"
      case heads = "n_heads"
      case kernel = "conv_kernel_size"
      case residualWidth = "residual_width"
    }

    func validate() throws {
      let hidden = modelWidth ?? Defaults.modelWidth
      let attentionHeads = heads ?? Defaults.heads
      let convolution = kernel ?? Defaults.kernel
      guard (features ?? Defaults.features) > 0, (layers ?? Defaults.layers) >= 0, hidden > 0,
        attentionHeads > 0, (channels ?? Defaults.channels) > 0,
        (expansion ?? Defaults.expansion) > 0,
        (residualWidth ?? Defaults.residualWidth) > 0, convolution > 0,
        !convolution.isMultiple(of: Limits.pair), hidden.isMultiple(of: attentionHeads)
      else { throw EstimationError.invalid("Check the D1 Omni FastConformer dimensions.") }
    }

    func workspace(width: Int64) throws -> Int64 {
      let bins = features ?? Defaults.features
      let depth = layers ?? Defaults.layers
      let hidden = modelWidth ?? Defaults.modelWidth
      let convChannels = channels ?? Defaults.channels
      let inner = expansion ?? Defaults.expansion
      let attentionHeads = heads ?? Defaults.heads
      let convKernel = kernel ?? Defaults.kernel
      let residual = residualWidth ?? Defaults.residualWidth
      // The centered STFT adds a frame. Three stride-two stages round each dimension up.
      let frames = Self.samples / Self.hop + 1
      let positions = (frames + Self.subsampling - 1) / Self.subsampling
      let front = try frontendWorkspace(frames: frames, bins: bins, channels: convChannels)
      let scalar = Limits.floatBytes
      let featureBuffers: Int64 = 20
      let feedForwardBuffers: Int64 = 6
      let relativeBuffers: Int64 = 4
      let scoreBuffers: Int64 = 8
      let adapterBuffers: Int64 = 7
      let rowBuffers = try sum(featureBuffers, product(feedForwardBuffers, inner), convKernel)
      let rowWidth = try product(hidden, rowBuffers)
      let relative = try product(positions, hidden, relativeBuffers, scalar)
      // Relative attention forms [heads, positions, 2 * positions - 1] before shifting.
      let scores = try product(attentionHeads, positions, positions, scoreBuffers, scalar)
      let encoder = try product(depth, sum(product(positions, rowWidth, scalar), relative, scores))
      let residualBuffers = try product(Limits.pair, residual)
      let adapterWidth = try sum(hidden, product(adapterBuffers, width), residualBuffers)
      let adapter = try product(positions, adapterWidth, scalar)
      return try sum(front, encoder, adapter)
    }

    private func frontendWorkspace(frames: Int64, bins: Int64, channels: Int64) throws -> Int64 {
      let scalar = Limits.floatBytes
      // The broker converts at most one second of stereo 96 kHz PCM at a time.
      let sourceSamples: Int64 = 192_000
      let maximumEncoded: Int64 = 16_777_216
      let waveformBuffers: Int64 = 4
      let spectraBuffers: Int64 = 5
      let melBuffers: Int64 = 6
      let subsamplingBuffers: Int64 = 8
      let monoPCM = try product(Self.samples, waveformBuffers, scalar)
      let sourcePCM = try product(sourceSamples, scalar)
      let waveform = try sum(monoPCM, sourcePCM, maximumEncoded)
      let spectra = try product(frames, Self.fft, spectraBuffers, scalar)
      let logarithms = try product(frames, bins, melBuffers, scalar)
      // The first stride has the largest padded time and frequency grid.
      let time = try sum(frames, 1) / Limits.pair
      let frequencies = try sum(bins, 1) / Limits.pair
      let subsampler = try product(time, frequencies, channels, subsamplingBuffers, scalar)
      return try sum(waveform, spectra, logarithms, subsampler)
    }
  }
}
