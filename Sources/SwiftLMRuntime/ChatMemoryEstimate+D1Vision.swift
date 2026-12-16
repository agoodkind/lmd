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
  struct D1Tower: Decodable {
    let hidden: Int64
    let intermediate: Int64
    let heads: Int64
    let patch: Int64
    let temporal: Int64
    let merge: Int64
    let channels: Int64

    enum CodingKeys: String, CodingKey {
      case hidden = "hidden_size"
      case intermediate = "intermediate_size"
      case heads = "num_attention_heads"
      case patch = "patch_size"
      case temporal = "temporal_patch_size"
      case merge = "spatial_merge_size"
      case channels = "in_channels"
    }
  }

  struct D1SetModel: Decodable {
    let text: LFM3Configuration
    let vision: D1Tower
    let downsample: Int64
    let projector: Int64

    enum CodingKeys: String, CodingKey {
      case text = "text_config"
      case vision = "vision_config"
      case downsample = "downsample_factor"
      case projector = "projector_hidden_size"
    }
  }

  struct D1ImageProcessor: Decodable {
    struct Size: Decodable {
      let shortestEdge: Int64?
      let longestEdge: Int64?
    }

    struct Settings: Decodable {
      let patchSize: Int64?
      let temporalPatchSize: Int64?
      let mergeSize: Int64?
      let size: Size?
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

  func setVision(
    _ model: ChatMemoryEstimate.D1SetModel, config: ChatMemoryEstimate.D1Metadata, directory: URL
  ) throws -> Int64 {
    let vision = model.vision
    let channels: Int64 = 3
    guard model.downsample == vision.merge, vision.merge > 0, vision.channels == channels,
      vision.temporal > 0, vision.patch > 0, model.projector > 0,
      vision.hidden > 0, vision.intermediate > 0, vision.heads > 0,
      vision.hidden.isMultiple(of: vision.heads)
    else { throw EstimationError.invalid("Check the D1 LFM3 vision and projector dimensions.") }
    guard let image = try Estimate.D1ImageProcessor.read(directory).first,
      image.patchSize == vision.patch, image.mergeSize == vision.merge,
      image.temporalPatchSize == vision.temporal, let minimum = image.size?.shortestEdge,
      let maximum = image.size?.longestEdge, minimum > 0, maximum >= minimum
    else { throw EstimationError.invalid("Match the D1 image processor to the LFM3 vision tower.") }
    guard images else { return 0 }

    let area = try Estimate.product(vision.merge, vision.merge)
    let stride = try Estimate.product(area, vision.patch, vision.patch)
    let defaultPixels: Int64 = 1_048_576
    let pixels = max(minimum, config.imagePixels ?? defaultPixels)
    // The processor rounds each edge to a patch group. At a 200:1 aspect ratio the
    // sum of the two edge lengths stays below 15 times the square root of the area.
    let edgeFactor = 15.0
    let groups = Double(pixels) / Double(stride)
    let upper = groups + edgeFactor * groups.squareRoot() + 1
    let active = upper < Double(tokens) ? Int64(upper.rounded(.up)) : tokens
    let patches = try Estimate.product(active, area)
    let values = try Estimate.product(vision.patch, vision.patch, vision.temporal, channels)
    let inputs = try Estimate.product(tokens, area, values, Limits.floatBytes)
    let encoding = try layerWork(
      hidden: vision.hidden,
      intermediate: vision.intermediate,
      queries: vision.hidden,
      rows: patches)
    let scores = try attentionWork(
      heads: vision.heads, dimension: vision.hidden / vision.heads, queries: patches, keys: patches)
    let projection = try Estimate.product(active, model.projector, Limits.pair, Limits.floatBytes)
    // Each group reuses the evaluated features and their concatenation.
    let features = try Estimate.product(
      tokens, Int64(model.text.hiddenSize), Limits.pair, Limits.floatBytes)
    log.debug("decision.d1_image_patches count=\(patches, privacy: .public)")
    return try Estimate.sum(inputs, features, encoding, scores, projection)
  }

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
