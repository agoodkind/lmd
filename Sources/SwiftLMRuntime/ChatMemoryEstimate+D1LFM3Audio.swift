//
//  ChatMemoryEstimate+D1LFM3Audio.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXDecisions

private let log = AppLogger.logger(category: "D1LFM3AudioMemory")

extension ChatMemoryEstimate {
  enum D1LFM3Audio {
    static let boundaries: Int64 = 2
    static let minimumSpan = boundaries + 1
    static let encoderStride: Int64 = 8
    static let firstStageStride: Int64 = 2
    static let secondStageStride: Int64 = 4
    static let downsampling = [firstStageStride, secondStageStride, encoderStride]
    static let inlineAudioQuota: Int64 = 16_777_216
  }
}

// MARK: - ChatMemoryEstimate.D1Budget

extension ChatMemoryEstimate.D1Budget {
  private typealias Geometry = ChatMemoryEstimate.D1LFM3Audio

  func omniAudioCosts(_ model: D1OmniAudioAdmission) throws -> Costs {
    let textWork = try setWorkspace(model.text, size: Int64(model.questionGroupSize))
    let precision = ChatMemoryEstimate.Limits.floatBytes
    guard images, tokens >= Geometry.minimumSpan else {
      return Costs(cache: 0, prefill: textWork, bytes: precision)
    }
    let positions = min(tokens - Geometry.boundaries, Int64(model.maximumAudioPositions))
    let audio = try omniAudioWorkspace(model, positions: positions)
    let workspace = try ChatMemoryEstimate.sum(textWork, audio)
    log.debug("decision.lfm3_omni_estimated_workspace bytes=\(workspace, privacy: .public)")
    return Costs(cache: 0, prefill: workspace, bytes: precision)
  }

  private func omniAudioWorkspace(_ model: D1OmniAudioAdmission, positions: Int64)
    throws -> Int64
  {
    let scalar = ChatMemoryEstimate.Limits.floatBytes
    let mel = Int64(model.melBins)
    let channels = Int64(model.convolutionChannels)
    let fftSize: Int64 = 400
    let fftBins = fftSize / ChatMemoryEstimate.Limits.pair + 1
    let frames = min(
      Int64(model.maximumAudioFrames),
      try ChatMemoryEstimate.product(positions, Geometry.encoderStride))
    let spectralBuffers: Int64 = 4
    let frontend = try ChatMemoryEstimate.product(
      frames, ChatMemoryEstimate.sum(fftSize, spectralBuffers * fftBins, mel), scalar)
    // Each stage can keep depthwise, pointwise and activated outputs during evaluation.
    let convBuffers: Int64 = 3
    var convolution: Int64 = 0
    for factor in Geometry.downsampling {
      let rounded = (frames + factor - 1) / factor
      convolution = try ChatMemoryEstimate.sum(
        convolution,
        ChatMemoryEstimate.product(rounded, mel / factor, channels, convBuffers, scalar))
    }
    let width = Int64(model.encoderWidth)
    let heads = Int64(model.encoderHeads)
    let work = try layerWork(
      hidden: width,
      intermediate: Int64(model.encoderIntermediate),
      queries: width,
      rows: positions)
    let keys = min(positions, try ChatMemoryEstimate.sum(Int64(model.encoderWindow), step))
    let scores = try attentionWork(
      heads: heads, dimension: width / heads, queries: min(step, positions), keys: keys)
    let layers = try ChatMemoryEstimate.product(
      Int64(model.encoderLayers), ChatMemoryEstimate.sum(work, scores))
    let projectedWidth = try ChatMemoryEstimate.product(
      Self.projections, Int64(model.text.hiddenSize))
    let projector = try ChatMemoryEstimate.product(
      positions, ChatMemoryEstimate.sum(width, projectedWidth), scalar)
    return try ChatMemoryEstimate.sum(
      Geometry.inlineAudioQuota, frontend, convolution, layers, projector)
  }
}
