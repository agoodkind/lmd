//
//  Qwen3OmniThinker+Chat.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let qwen3OmniVideoDelta = LMOutput.Key<MLXArray>("qwen3Omni.videoDelta")

extension Qwen3OmniThinker {
  private static let positionAxes = 3
  private static let matrixRank = 2

  var kvHeads: [Int] { language.kvHeads }
  var kvCacheStart: KVCacheStart { language.kvCacheStart }
  var loraLayers: [Module] { language.loraLayers }

  func prepare(
    _ input: LMInput,
    cache: [KVCache],
    state: LMOutput.State?,
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    let ids = input.text.tokens
    guard input.text.masksNothing,
      ids.ndim == Self.matrixRank, ids.dim(0) == 1, ids.dim(1) > 0
    else { throw VLMError.processing("Use one unpadded Qwen3 Omni text or audio prompt.") }
    let clip = try input.audio.map(Self.unpad)
    if let video = input.video {
      let marker = configuration.language.videoTokenId
      guard frameVideo, input.image == nil, let positions = video.positionIds,
        positions.dtype == .float32, positions.shape == [Self.positionAxes, 1, ids.dim(1)]
      else { throw VLMError.processing("Use the Qwen3 Omni frame-video processor.") }
      let embedded = try audioEmbeddings(ids, melAudio: [clip], allowedVisionMarker: marker)
      return try prepareVision(
        VisionInput(
          pixels: video.pixels,
          grids: video.frames,
          marker: marker,
          positions: positions
        ),
        ids: ids,
        embedded: embedded,
        cache: cache,
        prefill: prefill
      )
    }
    if let image = input.image {
      let marker = configuration.language.imageTokenId
      let embedded = try audioEmbeddings(ids, melAudio: [clip], allowedVisionMarker: marker)
      return try prepareVision(
        VisionInput(pixels: image.pixels, grids: image.frames, marker: marker, positions: nil),
        ids: ids,
        embedded: embedded,
        cache: cache,
        prefill: prefill
      )
    }
    let embedded = try audioEmbeddings(ids, melAudio: [clip])
    let total = ids.dim(1)
    var current = state
    func chunk(_ range: Range<Int>) -> LMOutput {
      let output = forward(
        ids[0..., range],
        embedded: embedded[0..., range, 0...],
        cache: cache,
        state: current,
        nextTokenOnly: true
      )
      current = output.state
      return output
    }
    let processed = try prefill.forEachChunk(total: total) { range in
      let output = chunk(range)
      eval(output.logits, cache)
    }
    let last = chunk(processed..<total)
    prefill.progress?(total, total)
    return .logits(LMOutput(logits: last.logits[0..., (-1)..., 0...], state: last.state))
  }

  func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput
  {
    let tokens = input.tokens
    let ids = tokens.ndim == 1 ? tokens.expandedDimensions(axis: 0) : tokens
    return forward(ids, embedded: nil, cache: cache, state: state, nextTokenOnly: false)
  }

  private struct VisionInput {
    let pixels: MLXArray
    let grids: [THW]?
    let marker: Int
    let positions: MLXArray?
  }

  private func prepareVision(
    _ input: VisionInput,
    ids: MLXArray,
    embedded: MLXArray,
    cache: [KVCache],
    prefill: PrefillParameters
  ) throws -> PrepareResult {
    let pixels = input.pixels
    let marker = input.marker
    let positions = input.positions
    let config = configuration.language
    guard let grids = input.grids, !grids.isEmpty,
      (cache.first?.offset ?? 0) == 0
    else {
      throw VLMError.processing("Use complete Qwen3 Omni image grids and a fresh prompt cache.")
    }
    let patch = config.visionConfiguration.patchSize
    let pixelWidth =
      config.visionConfiguration.inChannels * config.visionConfiguration.temporalPatchSize * patch
      * patch
    guard pixels.ndim == Self.matrixRank, pixels.dtype.isFloatingPoint, pixels.dim(-1) == pixelWidth
    else {
      throw VLMError.processing("Check the Qwen3 Omni still-image patch tensor.")
    }
    let tokens = ids.asArray(Int.self)
    let slots = try visionSlots(tokens, marker: marker, grids: grids, patchCount: pixels.dim(0))
    try Task.checkCancellation()
    let (features, deepstack) = vision(
      pixels.asType(vision.inputDType),
      gridTHW: grids
    )
    let shape = [slots.count, embedded.dim(-1)]
    guard features.shape == shape, deepstack.allSatisfy({ $0.shape == shape }) else {
      throw VLMError.processing("Match the Qwen3 Omni image features to the prepared markers.")
    }
    let merged = embedded.reshaped(embedded.shape)
    merged[0, MLXArray(slots), 0...] = features.asType(embedded.dtype)
    var state = LMOutput.State()
    if let positions {
      state[qwen3OmniVideoDelta] = positions.max() + Float(1 - tokens.count)
    }
    let output = language(
      ids,
      cache: cache,
      state: state,
      inputEmbeddings: merged,
      mask: nil,
      positionIds: positions,
      visualMask: ids .== marker,
      deepstackEmbeds: deepstack.map { $0.asType(embedded.dtype) },
      pixelValues: pixels,
      imageGridTHW: positions == nil ? grids : nil,
      videoGridTHW: positions == nil ? nil : grids,
      nextTokenOnly: true
    )
    prefill.progress?(tokens.count, tokens.count)
    return .logits(LMOutput(logits: output.logits[0..., (-1)..., 0...], state: output.state))
  }

  private func visionSlots(_ tokens: [Int], marker: Int, grids: [THW], patchCount: Int) throws
    -> [Int]
  {
    let config = configuration.language
    let merge = config.visionConfiguration.spatialMergeSize
    var remaining = patchCount
    var output = [Int]()
    var cursor = 0
    let video = marker == config.videoTokenId
    for grid in grids {
      guard grid.t > 0, video || grid.t == 1, grid.h > 0, grid.w > 0,
        grid.h.isMultiple(of: merge), grid.w.isMultiple(of: merge),
        grid.t <= remaining / grid.w / grid.h,
        let index = tokens[cursor...].firstIndex(of: marker),
        index > 0, tokens[index - 1] == config.visionStartTokenId
      else { throw VLMError.processing("Check each Qwen3 Omni still-image grid and delimiter.") }
      remaining -= grid.product
      let count = grid.t * (grid.h / merge) * (grid.w / merge)
      guard count < tokens.count - index else {
        throw VLMError.processing("Check the Qwen3 Omni image marker count.")
      }
      let end = index + count
      guard tokens[end] == config.visionEndTokenId,
        tokens[index..<end].allSatisfy({ $0 == marker })
      else {
        throw VLMError.processing("Check the Qwen3 Omni image marker span.")
      }
      output.append(contentsOf: index..<end)
      cursor = end + 1
    }
    guard remaining == 0, !tokens[cursor...].contains(marker) else {
      throw VLMError.processing("Provide exactly one Qwen3 Omni grid per image-marker span.")
    }
    return output
  }

  func nextTokenLogits(
    _ input: LMInput.Text,
    cache: [KVCache]?,
    state: LMOutput.State?
  ) -> LMOutput {
    let tokens = input.tokens
    let ids = tokens.ndim == 1 ? tokens.expandedDimensions(axis: 0) : tokens
    return forward(ids, embedded: nil, cache: cache, state: state, nextTokenOnly: true)
  }

  private func forward(
    _ ids: MLXArray,
    embedded: MLXArray?,
    cache: [KVCache]?,
    state: LMOutput.State?,
    nextTokenOnly: Bool
  ) -> LMOutput {
    let positions: MLXArray?
    if let videoDelta = state?[qwen3OmniVideoDelta], let offset = cache?.first?.offset {
      let base = MLXArray(offset..<offset + ids.dim(1)).asType(.float32) + videoDelta
      positions = broadcast(
        base.reshaped(1, 1, -1),
        to: [Self.positionAxes, ids.dim(0), ids.dim(1)]
      )
    } else {
      positions = nil
    }
    return language(
      ids,
      cache: cache,
      state: state,
      inputEmbeddings: embedded,
      mask: nil,
      positionIds: positions,
      visualMask: nil,
      deepstackEmbeds: nil,
      pixelValues: nil,
      imageGridTHW: nil,
      videoGridTHW: nil,
      nextTokenOnly: nextTokenOnly
    )
  }

  private static func unpad(_ input: LMInput.ProcessedAudio) throws -> AudioInput {
    let features = input.features
    let batchRank = 3
    guard features.ndim == batchRank, features.dim(0) > 0, features.dim(-1) > 0,
      features.dtype.isFloatingPoint, let mask = input.mask,
      mask.dtype.isInteger, mask.shape == [features.dim(0), features.dim(-1)]
    else { throw VLMError.processing("Provide Qwen3 Omni mel features and their frame mask.") }
    var clips = [MLXArray]()
    var lengths = [Int]()
    for index in 0..<features.dim(0) {
      let row = mask[index].asArray(Int.self)
      let count = row.prefix { $0 == 1 }.count
      guard count > 0, row.dropFirst(count).allSatisfy({ $0 == 0 }) else {
        throw VLMError.processing("The Qwen3 Omni frame mask must mark a nonempty prefix.")
      }
      clips.append(features[index, 0..., 0..<count])
      lengths.append(count)
    }
    return AudioInput(features: concatenated(clips, axis: 1), clipLengths: lengths)
  }
}
