//
//  LFM3Decision.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXDecisions
import MLXLMCommon
import MLXNN
import MLXVLM

/// D1 processes queries in blocks. Each block can read the full shared state.
final class D1SetAttention: BaseKVCache, KVCacheAttentionProtocol {
  let groups: MLXArray
  let window: Int?
  let step: Int

  init(
    groups: MLXArray,
    window: Int?,
    budget: Int
  ) {
    self.groups = groups
    self.window = window
    // Limit the size of the attention mask for long prompts.
    let maximumTile = 256
    let maximumCells = 8_388_608
    self.step = min(budget, maximumTile, max(1, maximumCells / groups.size))
    super.init()
  }

  private func visibility(rows: Range<Int>, columns: Range<Int>) -> MLXArray {
    if let window {
      let query = MLXArray(rows).expandedDimensions(axis: 1)
      let key = MLXArray(columns).expandedDimensions(axis: 0)
      return logicalAnd(query .>= key, (query - key) .< window)
    }
    let query = groups[rows].expandedDimensions(axis: 1)
    let key = groups[columns].expandedDimensions(axis: 0)
    return logicalOr(logicalOr(query .< 0, key .< 0), query .== key)
  }

  func updateAndAttend(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    scale: Float,
    mask _: MLXFast.ScaledDotProductAttentionMaskMode
  ) -> MLXArray {
    let sequenceAxis = 2
    let length = queries.dim(sequenceAxis)
    var chunks: [MLXArray] = []
    for start in stride(from: 0, to: length, by: step) {
      // The cache callback cannot throw. The caller checks cancellation before readout.
      if Task.isCancelled { return MLXArray.zeros(queries.shape, dtype: queries.dtype) }
      let rows = start..<min(start + step, length)
      let columns = window.map { max(0, start - $0 + 1)..<rows.upperBound } ?? (0..<length)
      let output = MLXFast.scaledDotProductAttention(
        queries: queries[.ellipsis, rows, 0...],
        keys: keys[.ellipsis, columns, 0...],
        values: values[.ellipsis, columns, 0...],
        scale: scale,
        mask: .array(visibility(rows: rows, columns: columns)))
      if step < length { eval(output) }
      chunks.append(output)
    }
    return chunks.count == 1 ? chunks[0] : concatenated(chunks, axis: sequenceAxis)
  }
}

// MARK: - LFM3Decision

final class LFM3Decision: Module, DecisionModel {
  let backbone: LFM3DecisionBackbone
  let settings: D1SetSettings
  let calibration: D1Calibration
  let specialTokens: [String]

  init(
    context: ModelContext,
    settings: D1SetSettings,
    calibration: D1Calibration,
    specialTokens: [String]
  ) throws {
    backbone = try LFM3DecisionBackbone(context: context)
    self.settings = settings
    self.calibration = calibration
    self.specialTokens = specialTokens
    super.init()
  }

  var decisionCapabilities: DecisionCapabilities {
    let maximumScoreLevels = 10
    return DecisionCapabilities(
      questionKinds: [.choice, .score, .bool],
      media: [.images],
      maximumScoreLevels: maximumScoreLevels)
  }

  /// Check the cumulative grid before resizing the source or constructing MLX arrays.
  private struct ImagePatches {
    let pixels: MLXArray
    let grid: THW
    let count: Int
  }

  private func prepareImage(
    width: Int, height: Int, previous: Int, limit: Int, pixels: () throws -> RGB8Image
  ) throws -> ImagePatches {
    let size = D1Prompt.cappedSize(width: width, height: height, maxPixels: settings.imagePixels)
    let plan = try imagePlan(width: size.width, height: size.height)
    let (count, overflow) = previous.addingReportingOverflow(plan.count)
    guard !overflow, count <= limit else {
      throw DecisionError.inputTooLong(
        positions: overflow ? Int.max : count,
        maximum: limit)
    }
    return try makePatches(pixels(), plan: plan)
  }

  private struct ImagePlan {
    let height: Int
    let width: Int
    let count: Int
  }

  private func imagePlan(width: Int, height: Int) throws -> ImagePlan {
    let scale = backbone.scale
    let factor = scale.patch * scale.merge
    let (rows, columns) = try backbone.targetSize(width: width, height: height)
    let (count, overflow) = (rows / factor).multipliedReportingOverflow(by: columns / factor)
    guard !overflow else { throw VLMError.processing("The D1 image grid is too large.") }
    return ImagePlan(height: rows, width: columns, count: count)
  }

  private func makePatches(_ source: RGB8Image, plan: ImagePlan) throws -> ImagePatches {
    let channels = 3
    let channelAxis = 3
    let widthAxis = 2
    let channelOrder = [0, channelAxis, 1, widthAxis]
    let scale = backbone.scale
    let norm = backbone.normalization
    let rgb = source.resizedPILBicubic(width: plan.width, height: plan.height)
    let values =
      MLXArray(rgb.bytes, [1, plan.height, plan.width, channels]).asType(.float32)
      / Float(UInt8.max)
    let normalized =
      (values - MLXArray(norm.mean.map(Float.init))) / MLXArray(norm.std.map(Float.init))
    let (pixels, grid) = try QwenVL.patchify(
      images: [normalized.transposed(axes: channelOrder)],
      mergeSize: scale.merge,
      patchSize: scale.patch,
      temporalPatchSize: scale.temporal)
    guard grid.product / scale.merge / scale.merge == plan.count else {
      throw VLMError.processing("The D1 image grid does not match the planned token count.")
    }
    return ImagePatches(pixels: pixels, grid: grid, count: plan.count)
  }

  private func prepareImages(_ images: [UserInput.Image], limit: Int) throws -> [ImagePatches] {
    var placeholders = 0
    return try images.map { image in
      try Task.checkCancellation()
      let patch = try decisionImageErrors {
        let source = try OrientedImage(image)
        return try prepareImage(
          width: source.width, height: source.height, previous: placeholders, limit: limit
        ) {
          D1Prompt.capPixels(source, maxPixels: settings.imagePixels)
        }
      }
      placeholders += patch.count
      return patch
    }
  }

  func decisionProbabilities(
    _ request: consuming DecisionRequest,
    tokenizer: any Tokenizer,
    options: DecisionExecutionOptions
  ) throws -> DecisionProbabilities {
    let limit = min(
      options.maximumInputTokens ?? Int.max, backbone.text.maxPositionEmbeddings ?? Int.max)
    let pictures = try prepareImages(request.images, limit: limit)
    let placeholders = pictures.reduce(0) { $0 + $1.count }
    let markup = pictures.reduce(into: "") { text, picture in
      text +=
        "<|vision_start|>" + String(repeating: "<|image|>", count: picture.count)
        + "<|vision_end|>"
    }

    var rows = [D1SetPrompt]()
    let vocabulary = 0..<backbone.text.vocabularySize
    for start in stride(from: 0, to: request.questions.count, by: settings.groupSize) {
      let end = min(start + settings.groupSize, request.questions.count)
      let row = try D1SetPrompt(
        state: request.state,
        media: markup,
        questions: request.questions[start..<end],
        tokenizer: tokenizer,
        settings: settings,
        calibration: calibration,
        specialTokens: specialTokens,
        limit: limit)
      guard row.tokens.allSatisfy(vocabulary.contains),
        row.slots.allSatisfy({ $0.forms.joined().allSatisfy(vocabulary.contains) })
      else { throw DecisionError.missingToken("D1 token ID outside the model vocabulary.") }
      let positions = row.tokens.indices.filter { row.tokens[$0] == backbone.imageID }
      guard positions.count == placeholders, positions.allSatisfy({ row.groups[$0] < 0 }),
        !row.tokens.contains(backbone.videoID)
      else { throw DecisionError.invalidImage("Check D1 image placeholders and tokenizer IDs.") }
      rows.append(row)
    }

    // All groups use the same images. Check every group before encoding them.
    let features = try pictures.map { patch in
      try Task.checkCancellation()
      let vectors = try backbone.features(patch.pixels, grid: patch.grid)
      guard vectors.shape == [patch.count, backbone.text.hiddenSize] else {
        throw DecisionError.invalidImage("The D1 vision tower returned an unexpected shape.")
      }
      eval(vectors)
      return vectors
    }
    let visual = features.isEmpty ? nil : concatenated(features, axis: 0)
    var probabilities = [[Double]]()
    for row in rows {
      try Task.checkCancellation()
      let hidden = try encode(row, features: visual, budget: options.tokenBudget)
      probabilities += try Self.read(hidden, slots: row.slots, decoder: backbone.decoder)
    }
    return DecisionProbabilities(
      probabilities: probabilities, inputTokens: rows.reduce(0) { $0 + $1.tokens.count })
  }

  func encode(
    _ row: D1SetPrompt,
    features: MLXArray?,
    budget: Int
  ) throws -> MLXArray {
    let decoder = backbone.decoder
    let input = decoder.embed(MLXArray(row.tokens).expandedDimensions(axis: 0))
    if let features {
      let indices = row.tokens.indices.filter { row.tokens[$0] == backbone.imageID }
      input[0, MLXArray(indices), 0...] = features.asType(input.dtype)
    }
    return try Self.encode(
      row,
      embeddings: input,
      decoder: decoder,
      configuration: backbone.text,
      budget: budget)
  }

  static func encode(
    _ row: D1SetPrompt,
    embeddings: MLXArray,
    decoder: LFM3ModelInner,
    configuration: LFM3Configuration,
    budget: Int
  ) throws -> MLXArray {
    let membership = MLXArray(row.groups)
    let full = D1SetAttention(
      groups: membership,
      window: nil,
      budget: budget)
    let sliding = D1SetAttention(
      groups: membership,
      window: configuration.slidingWindow,
      budget: budget)
    let cache: [KVCache] = configuration.layerTypes.map { type in
      switch type {
      case .fullAttention: full
      case .slidingAttention: sliding
      case .conv: MambaCache()
      }
    }
    let hidden = decoder(
      embeddings: embeddings,
      cache: cache,
      masks: .init(fullAttention: .some(.none), slidingAttention: .some(.none)))
    try Task.checkCancellation()
    return hidden[0]
  }

  static func read(
    _ hidden: MLXArray,
    slots: [D1SetPrompt.Slot],
    decoder: LFM3ModelInner
  ) throws -> [[Double]] {
    // Project only the answer tokens. An option may have several single-token spellings.
    let tables = slots.map { slot -> ([Int], MLXArray) in
      let ids = Array(Set(slot.forms.joined())).sorted()
      let weights = decoder.embed(MLXArray(ids))
      let logits = matmul(hidden[slot.position], weights.transposed()).asType(.float32)
      return (ids, logits)
    }
    eval(tables.map(\.1))
    try Task.checkCancellation()
    return try zip(slots, tables).map { slot, table in
      let values = table.1.asArray(Float.self)
      guard values.count == table.0.count, values.allSatisfy(\.isFinite) else {
        throw DecisionError.invalidProbabilities("D1 produced invalid answer scores.")
      }
      let scaled = values.map { Double($0) / slot.temperature }
      return D1Prompt.readout(
        slot.forms, logProbabilities: Dictionary(uniqueKeysWithValues: zip(table.0, scaled)))
    }
  }
}
