//
//  ChatMemoryEstimate+D1Vision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "D1VisionMemory")

extension ChatMemoryEstimate {
  struct D1ImageProcessor: Decodable {
    struct Settings: Decodable {
      let patchSize: Int64?
      let encoderPatchSize: Int64?
      let downsampleFactor: Int64?
      let tileSize: Int64?
      let minImageTokens: Int64?
      let maxImageTokens: Int64?
    }

    let imageProcessor: Settings?

    static func read(_ directory: URL) throws -> [Settings] {
      let decoder = JSONDecoder()
      decoder.allowsJSON5 = true
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      return try ["preprocessor_config.json", "processor_config.json"].compactMap { name in
        let url = directory.appendingPathComponent(name)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        let root = try decoder.decode(Self.self, from: data)
        return try root.imageProcessor ?? decoder.decode(Settings.self, from: data)
      }
    }
  }
}

// MARK: - D1 image processing

extension ChatMemoryEstimate.D1Budget {
  private typealias Estimate = ChatMemoryEstimate
  private typealias Limits = Estimate.Limits
  private typealias EstimationError = Estimate.EstimationError

  func branchVision(_ model: LFM2VLConfiguration, directory: URL) throws -> Int64 {
    let tower = model.visionConfiguration
    let hidden = Int64(tower.hiddenSize)
    let heads = Int64(tower.numAttentionHeads)
    let channels: Int64 = 3
    guard tower.numChannels == channels, heads > 0, hidden > 0, hidden.isMultiple(of: heads),
      tower.numHiddenLayers > 0, tower.intermediateSize > 0, model.projectorHiddenSize > 0
    else { throw EstimationError.invalid("Check the D1 SigLIP and projector dimensions.") }
    let views = try branchViews(model, directory: directory)
    guard images else { return 0 }
    log.debug("decision.d1_image_patches count=\(views.real, privacy: .public)")
    let patch = Int64(tower.patchSize)
    let values = try Estimate.product(patch, patch, channels)
    let inputs = try Estimate.product(views.padded, values, Limits.floatBytes)
    // SigLIP batches only views with equal patch counts and omits padded rows.
    let encoding = try layerWork(
      hidden: hidden,
      intermediate: Int64(tower.intermediateSize),
      queries: hidden,
      rows: views.real)
    let scores = try attentionWork(
      heads: heads, dimension: hidden / heads, queries: views.longest, keys: views.real)
    let width = try Estimate.sum(
      Int64(model.projectorHiddenSize), Int64(model.textConfiguration.hiddenSize))
    let features = try Estimate.product(tokens, width, Limits.pair, Limits.floatBytes)
    return try Estimate.sum(inputs, encoding, scores, features)
  }

  private struct Views {
    let real: Int64
    let padded: Int64
    let longest: Int64
  }

  private func branchViews(_ model: LFM2VLConfiguration, directory: URL) throws -> Views {
    let settings = try Estimate.D1ImageProcessor.read(directory)
    // LFM2 overlays processor_config.json on preprocessor_config.json.
    let defaultPatch: Int64 = 16
    let defaultTile: Int64 = 512
    let defaultMinimum: Int64 = 64
    let defaultMaximum: Int64 = 256
    let patch =
      settings.compactMap(\.encoderPatchSize).last
      ?? settings.compactMap(\.patchSize).last ?? defaultPatch
    let merge = settings.compactMap(\.downsampleFactor).last ?? Limits.pair
    let tile = settings.compactMap(\.tileSize).last ?? defaultTile
    let minimum = settings.compactMap(\.minImageTokens).last ?? defaultMinimum
    let maximum = settings.compactMap(\.maxImageTokens).last ?? defaultMaximum
    guard patch > 0, patch == model.visionConfiguration.patchSize,
      merge > 0, merge == model.downsampleFactor, minimum > 0, maximum >= minimum,
      tile > 0, tile.isMultiple(of: try Estimate.product(patch, merge))
    else { throw EstimationError.invalid("Match the D1 image processor to the SigLIP patch grid.") }
    let area = try Estimate.product(merge, merge)
    let edge = tile / patch
    let tilePatches = try Estimate.product(edge, edge)
    let longest = max(tilePatches, try Estimate.product(maximum, area))
    // Rounding down either resized edge can halve its length. The other resize
    // paths preserve at least the minimum token count or one full tile.
    let rounding: Int64 = 4
    let lower = max(1, min(minimum, maximum / rounding, tilePatches / area))
    let real = try Estimate.product(tokens, area)
    let padded = try Estimate.product(tokens / lower, longest)
    return Views(real: real, padded: padded, longest: min(longest, real))
  }
}
