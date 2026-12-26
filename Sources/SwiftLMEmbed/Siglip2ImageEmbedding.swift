//
//  Siglip2ImageEmbedding.swift
//  SwiftLMEmbed
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

// Copyright © 2026 MLX Swift LM Contributors.

import AppLogger
import Foundation
import LMDModels
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let log = AppLogger.logger(category: "Siglip2ImageEmbedding")

actor Siglip2ImageEmbedding: CountedMultimodalEmbedding {
  typealias Error = Siglip2Checkpoint.Error

  let supportedModalities: Set<EmbeddingModality>
  private let model: Siglip2ImageModel
  private let processor: Siglip2Checkpoint
  private let text: Siglip2TextEmbedding?

  static func register() async {
    let factory: MultimodalEmbeddingLoader = { configuration, tokenizerLoader in
      try await Siglip2ImageEmbedding(
        configuration: configuration, tokenizerLoader: tokenizerLoader)
    }
    for name in ["siglip", "siglip2"] {
      await MultimodalEmbeddingTypeRegistry.shared.registerModelType(name) { _ in factory }
    }
  }

  static func supportsCheckpoint(at directory: URL) -> Bool {
    do {
      _ = try settings(in: directory)
      return true
    } catch {
      log.debug("siglip.invalid_checkpoint path=\(directory.path, privacy: .public)")
      return false
    }
  }

  private static func settings(in directory: URL) throws -> Siglip2Checkpoint {
    try Siglip2Checkpoint(
      configuration: Data(contentsOf: directory.appending(component: "config.json")),
      processor: Data(contentsOf: directory.appending(component: "preprocessor_config.json")))
  }

  init(configuration: ResolvedModelConfiguration, tokenizerLoader: any TokenizerLoader)
    async throws
  {
    guard !configuration.excludedComponents.contains(.vision) else {
      throw OnDemandComponentError.unavailable(.vision)
    }
    let checkpoint = try Self.settings(in: configuration.modelDirectory)
    let visionModel = Siglip2ImageModel(checkpoint.vision, fixedConvolution: checkpoint.isFixed)
    try await loadWeights(
      modelDirectory: configuration.modelDirectory,
      model: visionModel,
      weightFileSelection: configuration.weightFileSelection)
    try Task.checkCancellation()
    if let textSettings = checkpoint.text {
      try textSettings.validate(visionWidth: checkpoint.vision.hiddenSize)
      text = try await Siglip2TextEmbedding(
        configuration: configuration, settings: textSettings, tokenizerLoader: tokenizerLoader)
      supportedModalities = [.text, .image]
    } else {
      text = nil
      supportedModalities = [.image]
    }
    model = visionModel
    processor = checkpoint
    log.info("siglip.loaded fixed=\(checkpoint.isFixed, privacy: .public)")
  }

  func embed(_ inputs: sending [EmbeddingInput], task _: EmbeddingTask) throws
    -> [[Float]]
  {
    try embedWithUsage(inputs).vectors
  }

  func embedWithUsage(_ inputs: sending [EmbeddingInput]) throws -> EmbeddingBatch {
    let minimumNorm: Float = 1e-12
    var vectors: [[Float]] = []
    var counts: [Int] = []
    for (index, input) in inputs.enumerated() {
      try Task.checkCancellation()
      guard input.parts.count == 1 else {
        throw Error.unsupportedInput
      }
      let encoded: MLXArray
      let count: Int
      switch input.parts[0] {
      case .image(let image):
        let patches = try processor.prepare(image)
        let (height, width) = patches.spatialShapes[0]
        let hidden = model.vision(
          patches.pixels, spatialShapes: patches.spatialShapes, mask: nil)
        encoded = model.head(hidden)
        count = height * width
      case .text(let value):
        guard let text else { throw Error.unsupportedInput }
        (encoded, count) = try text.encode(value, index: index)
      case .audio, .video:
        throw Error.unsupportedInput
      }
      let pooled = encoded.asType(.float32)
      let vector = pooled / maximum(MLXLinalg.norm(pooled), MLXArray(minimumNorm))
      try MLX.checkedEval(vector)
      try Task.checkCancellation()
      let values = vector.asArray(Float.self)
      guard values.allSatisfy(\.isFinite), values.contains(where: { $0 != 0 }) else {
        throw Error.invalidEmbedding
      }
      vectors.append(values)
      counts.append(count)
    }
    return EmbeddingBatch(vectors: vectors, tokenCounts: counts)
  }
}

// MARK: - Siglip2ImageModel

final class Siglip2ImageModel: Module, BaseLanguageModel {
  @ModuleInfo(key: "vision_model") var vision: Siglip2NaFlex.VisionModel
  let head: PoolingHead
  private let width: Int
  private let fixedPatchSize: Int?
  var excludedCheckpointNamespaces: [String] { ["text_model", "logit_scale", "logit_bias"] }

  init(_ config: Siglip2NaFlex.Configuration, fixedConvolution: Bool = false) {
    _vision.wrappedValue = Siglip2NaFlex.VisionModel(config)
    head = PoolingHead(config)
    width = config.hiddenSize
    fixedPatchSize = fixedConvolution ? config.patchSize : nil
  }

  func sanitize(weights: [String: MLXArray]) throws -> [String: MLXArray] {
    let channels = 3
    let prefix = "vision_model.head."
    var result = weights.filter { !$0.key.hasPrefix(prefix) }
    if let patch = fixedPatchSize {
      let name = "vision_model.embeddings.patch_embedding.weight"
      guard let convolution = result[name], convolution.shape == [width, channels, patch, patch],
        weights.values.allSatisfy({ [.float16, .bfloat16, .float32].contains($0.dtype) })
      else { throw Siglip2ImageEmbedding.Error.unsupportedCheckpoint }
      // The shared tower flattens each patch in row, column, channel order.
      let firstSpatial = 2
      let secondSpatial = 3
      result[name] = convolution.transposed(0, firstSpatial, secondSpatial, 1).reshaped(
        width, patch * patch * channels)
    }
    let projections = ["q_proj", "k_proj", "v_proj"]
    for (key, value) in weights where key.hasPrefix(prefix) {
      let name = String(key.dropFirst(prefix.count))
      if name == "attention.in_proj_weight" || name == "attention.in_proj_bias" {
        let weight = name.hasSuffix("weight")
        guard
          value.shape
            == (weight ? [projections.count * width, width] : [projections.count * width])
        else {
          throw Siglip2ImageEmbedding.Error.unsupportedCheckpoint
        }
        let suffix = weight ? "weight" : "bias"
        for (index, projection) in projections.enumerated() {
          result["head.attention.\(projection).\(suffix)"] =
            value[(index * width)..<((index + 1) * width)]
        }
      } else {
        result["head." + name] = value
      }
    }
    return result
  }

  /// The learned probe queries every patch in the image.
  final class ProbeAttention: Module {
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "out_proj") var output: Linear
    private let heads: Int
    private let scale: Float
    private let tokenAxis = 2

    init(width: Int, heads: Int) {
      self.heads = heads
      scale = 1 / Float(width / heads).squareRoot()
      _query.wrappedValue = Linear(width, width)
      _key.wrappedValue = Linear(width, width)
      _value.wrappedValue = Linear(width, width)
      _output.wrappedValue = Linear(width, width)
    }

    func callAsFunction(_ probe: MLXArray, _ patches: MLXArray) -> MLXArray {
      let attended = MLXFast.scaledDotProductAttention(
        queries: split(query(probe)),
        keys: split(key(patches)),
        values: split(value(patches)),
        scale: scale,
        mask: .none)
      return output(attended.swappedAxes(1, tokenAxis).reshaped(probe.shape))
    }

    private func split(_ projected: MLXArray) -> MLXArray {
      projected.reshaped(projected.dim(0), projected.dim(1), heads, -1)
        .swappedAxes(1, tokenAxis)
    }
  }

  final class PoolingHead: Module {
    @ParameterInfo var probe: MLXArray
    let attention: ProbeAttention
    let layernorm: LayerNorm
    let mlp: Siglip2NaFlex.MLP

    init(_ config: Siglip2NaFlex.Configuration) {
      _probe.wrappedValue = MLXArray.zeros([1, 1, config.hiddenSize])
      attention = ProbeAttention(width: config.hiddenSize, heads: config.numAttentionHeads)
      layernorm = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
      mlp = Siglip2NaFlex.MLP(config)
    }

    func callAsFunction(_ hidden: MLXArray) -> MLXArray {
      let output = attention(probe, hidden)
      return (output + mlp(layernorm(output)))[0, 0]
    }
  }
}
