//
//  CoreMLPrefill.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CoreML
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "CoreMLPrefill")

/// Input IDs and positions are int32 [1, N]. The sidecar emits post-RoPE key_i and
/// value_i for every MLX layer, with shape [1, kvHeads, N, headDim].
public final class CoreMLPrefill: @unchecked Sendable {
  public struct Failure: LocalizedError, CustomStringConvertible {
    public let description: String
    public var errorDescription: String? { description }

    public init(_ message: String) { description = "Core ML prefill: \(message)" }
  }

  public struct Status: Encodable, Sendable {
    let enabled = true
    public let prefixTokens: Int
    public let plannedOperations: Int
    public let anePreferredOperations: Int
    public var predictions = 0
    var skippedShort = 0
    var failures = 0
  }

  private struct Layout: Sendable {
    let heads: Int
    let dimension: Int
    let dtype: DType
  }

  enum SplitStage: String, CaseIterable {
    case head, projections, tail

    static let projectionNames = ["k", "v", "q"]
    var filename: String { rawValue + ".mlmodelc" }
    var units: MLComputeUnits { self == .projections ? .cpuAndNeuralEngine : .cpuOnly }

    func signature(_ checkpoint: String) -> String { checkpoint + ":qwen2-split-v1:" + rawValue }
  }

  public struct SplitModels {
    let head: MLModel
    let projections: MLModel
    let tail: MLModel
    public static let width = 256

    @available(macOS 15, *)
    static func load(
      _ bundle: URL, config: CoreMLPrefillExporter.Configuration, signature: String
    ) async throws -> Self {
      let length = width
      try CoreMLPrefillExporter.validateSplit(config, length: length)
      let activation = [1, length, config.hiddenSize]
      let projected = Dictionary(
        uniqueKeysWithValues: SplitStage.projectionNames.map { name in
          (
            name,
            [
              1, length,
              (name == "q" ? config.numAttentionHeads : config.numKeyValueHeads) * config.width,
            ]
          )
        })
      let cacheShape = [1, config.numKeyValueHeads, length, config.width]
      let outputs = Dictionary(
        uniqueKeysWithValues: (0..<config.numHiddenLayers).flatMap { index in
          [("key_\(index)", cacheShape), ("value_\(index)", cacheShape)]
        })
      func loadStage(_ stage: SplitStage, inputs: [String: [Int]], outputs: [String: [Int]])
        async throws
        -> MLModel
      {
        let options = MLModelConfiguration()
        options.computeUnits = stage.units
        let stageModel = try await MLModel.load(
          contentsOf: bundle.appendingPathComponent(stage.filename), configuration: options)
        let description = stageModel.modelDescription
        let metadata = description.metadata[.creatorDefinedKey] as? [String: String]
        func matches(_ features: [String: MLFeatureDescription], _ shapes: [String: [Int]]) -> Bool
        {
          Set(features.keys) == Set(shapes.keys)
            && shapes.allSatisfy { name, shape in
              let constraint = features[name]?.multiArrayConstraint
              let integer = name == "input_ids" || name == "position_ids"
              return constraint?.shape.map(\.intValue) == shape
                && constraint?.dataType == (integer ? .int32 : .float16)
            }
        }
        guard metadata?[signatureKey] == stage.signature(signature),
          matches(description.inputDescriptionsByName, inputs),
          matches(description.outputDescriptionsByName, outputs)
        else { throw Failure("Check the signature and tensor interface of \(stage.filename).") }
        return stageModel
      }
      let headModel = try await loadStage(
        .head,
        inputs: ["input_ids": [1, length]],
        outputs: ["residual": activation, "normalized": activation])
      let projectionModel = try await loadStage(
        .projections, inputs: ["normalized": activation], outputs: projected)
      var tailInputs = projected
      tailInputs["residual"] = activation
      tailInputs["position_ids"] = [1, length]
      let tailModel = try await loadStage(.tail, inputs: tailInputs, outputs: outputs)
      return Self(head: headModel, projections: projectionModel, tail: tailModel)
    }

    func predict(_ input: MLFeatureProvider) throws -> MLFeatureProvider {
      func feature(_ provider: MLFeatureProvider, _ name: String) throws -> MLFeatureValue {
        guard let value = provider.featureValue(for: name), value.type == .multiArray else {
          throw Failure("Missing split feature \(name).")
        }
        return value
      }
      let headResult = try head.prediction(
        from: MLDictionaryFeatureProvider(dictionary: [
          "input_ids": feature(input, "input_ids")
        ]))
      try Task.checkCancellation()
      let projected = try projections.prediction(
        from: MLDictionaryFeatureProvider(dictionary: [
          "normalized": feature(headResult, "normalized")
        ]))
      var inputs = [
        "position_ids": try feature(input, "position_ids"),
        "residual": try feature(headResult, "residual"),
      ]
      for name in SplitStage.projectionNames { inputs[name] = try feature(projected, name) }
      try Task.checkCancellation()
      return try tail.prediction(from: MLDictionaryFeatureProvider(dictionary: inputs))
    }
  }

  private static let chunkBytes = 1_048_576
  private static let arraysPerLayer = 2
  private static let inputRank = 2
  private static let cacheRank = 4
  private static let tokenAxis = 2
  private static let dimensionAxis = 3

  // The lock serializes MLModel prediction and status updates.
  private let lock = NSLock()
  private let model: MLModel
  private let split: SplitModels?
  private let layers: [Layout]
  private var counters: Status
  static let signatureKey = "swiftlm.prefill.sha256"

  private init(_ model: MLModel, layers: [Layout], status: Status, split: SplitModels? = nil) {
    self.model = model
    self.split = split
    self.layers = layers
    self.counters = status
  }

  public var status: Status { lock.withLock { counters } }

  public func statusJSON() throws -> String {
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    guard let json = String(data: try encoder.encode(status), encoding: .utf8) else {
      throw Failure("Cannot encode the Core ML status as UTF-8.")
    }
    return json
  }

  /// SHA-256 over sorted UTF-8 filenames, a zero byte after each name, and each
  /// file's raw 32-byte SHA-256 digest. Include config.json and every safetensors shard.
  public static func signature(directory: URL) throws -> String {
    let files = try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil
    )
    .filter { $0.lastPathComponent == "config.json" || $0.pathExtension == "safetensors" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard files.contains(where: { $0.lastPathComponent == "config.json" }),
      files.contains(where: { $0.pathExtension == "safetensors" })
    else { throw Failure("A local safetensors checkpoint and config.json are required.") }
    var hash = SHA256()
    for file in files {
      let handle = try FileHandle(forReadingFrom: file)
      defer {
        do {
          try handle.close()
        } catch {
          log.error(
            "coreml.checkpoint_close_failed error=\(String(describing: error), privacy: .public)")
        }
      }
      var content = SHA256()
      while let data = try handle.read(upToCount: chunkBytes), !data.isEmpty {
        try Task.checkCancellation()
        content.update(data: data)
      }
      hash.update(data: Data(file.lastPathComponent.utf8))
      hash.update(data: Data([0]))
      hash.update(data: Data(content.finalize()))
    }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
  }

  static func supportsQwen35(_ config: Qwen35TextConfiguration) -> Bool {
    config.numExperts == 0 && !config.resolvedLayerTypes.isEmpty
      && config.resolvedLayerTypes.allSatisfy { $0 == "full_attention" }
  }
}

// MARK: - CoreMLPrefill

extension CoreMLPrefill {
  public static func load(url: URL, container: ModelContainer) async throws -> CoreMLPrefill {
    guard #available(macOS 14.4, *) else { throw Failure("macOS 14.4 or later is required.") }
    let isSplit = url.pathExtension == "swiftlmsplit"
    guard isSplit || url.pathExtension == "mlmodelc",
      FileManager.default.fileExists(atPath: url.path)
    else { throw Failure("Provide a compiled .mlmodelc directory or a .swiftlmsplit bundle.") }
    guard case .directory(let directory) = await container.configuration.id else {
      throw Failure("Use a local model directory.")
    }
    let layouts = try await cacheLayouts(container, directory: directory, isSplit: isSplit)
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    let expected = try signature(directory: directory)
    if isSplit {
      guard #available(macOS 15, *) else {
        throw Failure("Split prefill requires macOS 15 or later.")
      }
      let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
      let decoder = JSONDecoder()
      decoder.keyDecodingStrategy = .convertFromSnakeCase
      let modelConfig = try decoder.decode(CoreMLPrefillExporter.Configuration.self, from: data)
      let stages = try await SplitModels.load(url, config: modelConfig, signature: expected)
      guard layouts.count == modelConfig.numHiddenLayers,
        layouts.allSatisfy({ layout in
          layout.heads == modelConfig.numKeyValueHeads && layout.dimension == modelConfig.width
        })
      else { throw Failure("The split bundle does not match the MLX cache geometry.") }
      let result = try await planned(
        url.appendingPathComponent(SplitStage.projections.filename), configuration: config)
      let initialStatus = Status(
        prefixTokens: SplitModels.width,
        plannedOperations: result.count,
        anePreferredOperations: result.ane)
      return CoreMLPrefill(stages.tail, layers: layouts, status: initialStatus, split: stages)
    }
    let loaded = try await MLModel.load(contentsOf: url, configuration: config)
    let count = try validate(loaded.modelDescription, expected: expected, layouts: layouts)
    let result = try await planned(url, configuration: config)
    let initialStatus = Status(
      prefixTokens: count, plannedOperations: result.count, anePreferredOperations: result.ane)
    return CoreMLPrefill(loaded, layers: layouts, status: initialStatus)
  }

  private static func cacheLayouts(
    _ container: ModelContainer, directory: URL, isSplit: Bool
  ) async throws -> [Layout] {
    try await container.perform { context -> [Layout] in
      if isSplit, !(context.model is Qwen2Model) {
        throw Failure("Split prefill requires a Qwen2 target.")
      }
      let qwen35: Bool
      if let loaded = context.model as? Qwen35TextModel {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        qwen35 = config.modelType == "qwen3_5_text" && supportsQwen35(loaded.configuration)
      } else {
        qwen35 = false
      }
      guard
        context.model is Qwen2Model || context.model is Qwen3Model
          || context.model is LlamaModel || qwen35
      else { throw Failure("Use dense Qwen2, Qwen3, Qwen3.5 text or Llama with full attention.") }
      let cache = try context.model.newCache(parameters: nil)
      guard !cache.isEmpty, cache.allSatisfy({ type(of: $0) == KVCacheSimple.self }) else {
        throw Failure("A full-attention KV cache is required.")
      }
      // Query the loaded graph, including grouped-query attention and independent head sizes.
      _ = context.model(MLXArray([Int32(0)], [1, 1]), cache: cache)
      return try cache.map { layer in
        let state = layer.state
        guard state.count == arraysPerLayer, state[0].ndim == cacheRank,
          state[0].shape == state[1].shape,
          state[0].dtype == state[1].dtype, state[0].dim(0) == 1, state[0].dim(tokenAxis) == 1
        else { throw Failure("Unexpected MLX key/value layout.") }
        return Layout(
          heads: state[0].dim(1), dimension: state[0].dim(dimensionAxis), dtype: state[0].dtype)
      }
    }
  }

  private static func validate(
    _ description: MLModelDescription, expected: String, layouts: [Layout]
  ) throws -> Int {
    let metadata = description.metadata[.creatorDefinedKey] as? [String: String]
    guard metadata?[signatureKey] == expected else {
      throw Failure("The sidecar must declare \(signatureKey) = \(expected) for this checkpoint.")
    }
    let inputs = description.inputDescriptionsByName
    guard Set(inputs.keys) == ["input_ids", "position_ids"],
      let ids = inputs["input_ids"]?.multiArrayConstraint,
      let positions = inputs["position_ids"]?.multiArrayConstraint,
      ids.dataType == .int32, positions.dataType == .int32,
      ids.shape == positions.shape, ids.shape.count == inputRank,
      ids.shape[0].intValue == 1, ids.shape[1].intValue > 0,
      ids.shape[1].intValue <= Int32.max
    else { throw Failure("Expected int32 input_ids and position_ids with the same [1, N] shape.") }
    let count = ids.shape[1].intValue
    let outputs = description.outputDescriptionsByName
    guard outputs.count == layouts.count * arraysPerLayer else {
      throw Failure("Incorrect number of KV outputs.")
    }
    for (index, layer) in layouts.enumerated() {
      for name in ["key_\(index)", "value_\(index)"] {
        let shape = [1, layer.heads, count, layer.dimension]
        guard let constraint = outputs[name]?.multiArrayConstraint,
          constraint.shape.map(\.intValue) == shape,
          constraint.dataType == .float16 || constraint.dataType == .float32
        else {
          throw Failure("Expected \(name) with shape \(shape) and float16 or float32 values.")
        }
      }
    }
    return count
  }

  @available(macOS 14.4, *)
  private static func planned(_ url: URL, configuration: MLModelConfiguration) async throws -> (
    count: Int, ane: Int
  ) {
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
    let devices: [MLComputeDevice]
    switch plan.modelStructure {
    case .neuralNetwork(let network):
      devices = network.layers.compactMap { plan.deviceUsage(for: $0)?.preferred }
    case .program(let program):
      devices = program.functions.values.flatMap(\.block.operations)
        .compactMap { plan.deviceUsage(for: $0)?.preferred }
    default: throw Failure("Use a neural network or ML program.")
    }
    let preferred = devices.filter { device in
      if case .neuralEngine = device { return true }
      return false
    }.count
    return (devices.count, preferred)
  }

  /// Keep at least one prompt token for MLX to produce the next-token logits.
  public func apply(tokens: [Int], cache: [KVCache]) throws -> Int? {
    try lock.withLock {
      let width = counters.prefixTokens
      guard tokens.count > width else {
        counters.skippedShort += 1
        return nil
      }
      do {
        guard cache.count == layers.count,
          cache.allSatisfy({ type(of: $0) == KVCacheSimple.self && $0.offset == 0 })
        else { throw Failure("Expected an empty full-attention cache.") }
        try Task.checkCancellation()
        let ids = try tokens.prefix(width).map { token -> Int32 in
          guard let value = Int32(exactly: token), value >= 0 else {
            throw Failure("Invalid token ID.")
          }
          return value
        }
        let input = try MLDictionaryFeatureProvider(dictionary: [
          "input_ids": MLMultiArray(MLShapedArray<Int32>(scalars: ids, shape: [1, width])),
          "position_ids": MLMultiArray(
            MLShapedArray<Int32>(scalars: (0..<width).map(Int32.init), shape: [1, width])),
        ])
        let result = try split?.predict(input) ?? model.prediction(from: input)
        var states: [[MLXArray]] = []
        for (index, layer) in layers.enumerated() {
          let shape = [1, layer.heads, width, layer.dimension]
          let state = try ["key_\(index)", "value_\(index)"].map { name -> MLXArray in
            guard let array = result.featureValue(for: name)?.multiArrayValue,
              array.shape.map(\.intValue) == shape
            else { throw Failure("Unexpected output for \(name).") }
            switch array.dataType {
            case .float16:
              return MLXArray(MLShapedArray<Float16>(array).scalars, shape).asType(layer.dtype)
            case .float32:
              return MLXArray(MLShapedArray<Float>(array).scalars, shape).asType(layer.dtype)
            default: throw Failure("Unexpected element type for \(name).")
            }
          }
          states.append(state)
        }
        try Task.checkCancellation()
        for (var layer, state) in zip(cache, states) { layer.state = state }
        counters.predictions += 1
        return width
      } catch {
        counters.failures += 1
        throw error
      }
    }
  }
}
