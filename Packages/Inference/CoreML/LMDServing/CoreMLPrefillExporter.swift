//
//  CoreMLPrefillExporter.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CoreML
import Foundation
import MLX
import MLXLLM

private let log = AppLogger.logger(category: "CoreMLPrefillExporter")

// MARK: - CoreMLPrefillExporter

public enum CoreMLPrefillExporter {
  typealias Failure = CoreMLPrefill.Failure

  static let attentionQueryRows = 128
  static let projectionPair = 2
  static let rotaryPair = 2
  static let cacheOutputsPerLayer = 2
  static let minimumSplitLayers = 2

  private enum Defaults {
    static let qwen35Epsilon: Float = 1e-6
    static let qwen35Fraction: Float = 0.25
    static let qwen35Theta: Float = 100_000
    static let llamaTheta: Float = 10_000
    static let qwenTheta: Float = 1_000_000
    static let qwen35Limit = 131_072
    static let qwen3Limit = 32_768
  }

  private enum GroupSize: Int {
    case large = 128
    case medium = 64
    case small = 32
  }

  private enum BitWidth: Int {
    case bits2 = 2
    case bits3 = 3
    case bits4 = 4
    case bits5 = 5
    case bits6 = 6
    case bits8 = 8
  }

  struct Configuration: Decodable {
    struct Quantization: Decodable {
      let groupSize: Int
      let bits: Int
      let mode: String?
    }
    struct RopeParameters: Decodable {
      let type: String?
      let ropeType: String?
      let ropeTheta: Float?
      let partialRotaryFactor: Float?
    }

    struct Flag: Decodable {
      let enabled: Bool

      init(from decoder: Decoder) throws {
        enabled = try decoder.singleValueContainer().decode(Bool.self)
      }
    }

    let modelType: String
    let hiddenSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int?
    let intermediateSize: Int
    let vocabSize: Int
    let rmsNormEps: Float?
    let ropeTheta: Float?
    let partialRotaryFactor: Float?
    let maxPositionEmbeddings: Int?
    let ropeTraditional: Flag?
    let hiddenAct: String?
    let attentionBias: Flag?
    let mlpBias: Flag?
    let useSlidingWindow: Flag?
    let ropeScaling: [String: Ignored]?
    let ropeParameters: RopeParameters?
    let quantization: Quantization?

    struct Ignored: Decodable {
      init(from _: Decoder) {
        // Core ML rejects the entire scaling dictionary regardless of its values.
      }
    }

    var width: Int { headDim ?? hiddenSize / numAttentionHeads }

    var qwen35: Bool { modelType == "qwen3_5_text" }
    var normalizeQueryKey: Bool { modelType == "qwen3" || qwen35 }
    var epsilon: Float { rmsNormEps ?? (qwen35 ? Defaults.qwen35Epsilon : .nan) }

    var rotaryWidth: Int {
      guard qwen35 else { return width }
      let fraction =
        (ropeParameters == nil ? partialRotaryFactor : ropeParameters?.partialRotaryFactor)
        ?? Defaults.qwen35Fraction
      guard fraction.isFinite, fraction > 0, fraction <= 1 else { return 0 }
      return Int(Float(width) * fraction)
    }

    // Match the position defaults in the MLXLLM configuration decoders.
    var theta: Float {
      if qwen35 {
        return (ropeParameters == nil ? ropeTheta : ropeParameters?.ropeTheta)
          ?? Defaults.qwen35Theta
      }
      return ropeTheta ?? (modelType == "llama" ? Defaults.llamaTheta : Defaults.qwenTheta)
    }

    var contextLimit: Int? {
      if let maxPositionEmbeddings { return maxPositionEmbeddings }
      if qwen35 { return Defaults.qwen35Limit }
      return modelType == "qwen3" ? Defaults.qwen3Limit : nil
    }

    func validate(length: Int) throws {
      guard ["qwen2", "qwen3", "qwen3_5_text", "llama"].contains(modelType),
        hiddenAct == nil || hiddenAct == "silu", ropeTraditional?.enabled != true,
        ropeScaling == nil, useSlidingWindow?.enabled != true
      else {
        throw Failure(
          "Use dense Qwen2, Qwen3, Qwen3.5 text or Llama with SiLU, full attention and unscaled RoPE."
        )
      }
      if let ropeParameters {
        guard qwen35, (ropeParameters.type ?? ropeParameters.ropeType ?? "default") == "default"
        else {
          throw Failure("Use unscaled rotary positions for Core ML prefill.")
        }
      }
      let sizes = [
        hiddenSize, numHiddenLayers, numAttentionHeads, numKeyValueHeads,
        intermediateSize, vocabSize, length,
      ]
      guard sizes.allSatisfy({ $0 > 0 && $0 <= Int32.max }),
        contextLimit.map({ length < $0 }) ?? true,
        width > 0, width <= Int32.max, width.isMultiple(of: rotaryPair),
        rotaryWidth > 0, rotaryWidth <= width, rotaryWidth.isMultiple(of: rotaryPair),
        numAttentionHeads.isMultiple(of: numKeyValueHeads),
        headDim != nil || hiddenSize.isMultiple(of: numAttentionHeads),
        modelType != "qwen2" || hiddenSize == numAttentionHeads * width,
        modelType != "qwen3" || headDim != nil,
        numAttentionHeads * width <= Int32.max,
        modelType == "llama"
          || (mlpBias?.enabled != true && (qwen35 || attentionBias?.enabled != true)),
        numAttentionHeads * length <= Int(Int32.max) / min(length, attentionQueryRows),
        length * max(hiddenSize, intermediateSize, numAttentionHeads * width) <= Int32.max,
        theta.isFinite, theta > 0, epsilon.isFinite, epsilon > 0
      else {
        throw Failure("Check model dimensions and specify a prefix shorter than the model context.")
      }
      if qwen35, projectionPair * numAttentionHeads * width > Int(Int32.max) / length {
        throw Failure("The gated Qwen3.5 query tensor exceeds the Core ML dimensions.")
      }
      if let quantization {
        guard quantization.mode == nil || quantization.mode == "affine",
          GroupSize(rawValue: quantization.groupSize) != nil,
          BitWidth(rawValue: quantization.bits) != nil
        else {
          throw Failure("Use floating-point or MLX affine weights.")
        }
      }
    }
  }
}

// MARK: - Export

extension CoreMLPrefillExporter {
  public static func export(directory: URL, length: Int, split: Bool = false) async throws -> URL {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("CoreMLPrefillExporter.export")
    defer { signposter.endInterval("CoreMLPrefillExporter.export", interval) }
    guard #available(macOS 15, *) else { throw Failure("Export requires macOS 15 or later.") }
    let manager = FileManager.default
    let destination = directory.appendingPathComponent(
      split ? "prefill.swiftlmsplit" : "prefill.mlmodelc"
    )
    guard !manager.fileExists(atPath: destination.path) else {
      throw Failure(
        "Move the existing \(destination.lastPathComponent) before exporting another model."
      )
    }
    let config = try readConfiguration(directory: directory, length: length)
    let signature = try CoreMLPrefill.signature(directory: directory)
    if split {
      return try await exportSplit(
        directory: directory,
        destination: destination,
        length: length,
        config: config,
        signature: signature
      )
    }
    let package = manager.temporaryDirectory.appendingPathComponent(
      UUID().uuidString + ".mlpackage"
    )
    defer { removeTemporaryItem(package) }
    try build(
      package: package,
      directory: directory,
      length: length,
      config: config,
      signature: signature
    )
    try Task.checkCancellation()
    let compiled = try await MLModel.compileModel(at: package)
    defer { removeTemporaryItem(compiled) }
    let options = MLModelConfiguration()
    options.computeUnits = .cpuAndNeuralEngine
    let model = try await MLModel.load(contentsOf: compiled, configuration: options)
    let attributes = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
    guard attributes?[CoreMLPrefill.signatureKey] == signature,
      model.modelDescription.outputDescriptionsByName.count == config.numHiddenLayers
        * cacheOutputsPerLayer,
      try CoreMLPrefill.signature(directory: directory) == signature
    else {
      throw Failure("Check the compiled outputs and the checkpoint signature.")
    }
    try Task.checkCancellation()
    try manager.moveItem(at: compiled, to: destination)
    log.notice("prefill.exported path=\(destination.path, privacy: .public)")
    return destination
  }

  private static func readConfiguration(directory: URL, length: Int) throws -> Configuration {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let metadata = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let config = try decoder.decode(Configuration.self, from: metadata)
    try config.validate(length: length)
    if config.qwen35 {
      let target = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: metadata)
      guard CoreMLPrefill.supportsQwen35(target) else {
        throw Failure("Use dense Qwen3.5 text with full attention in every layer.")
      }
    }
    return config
  }

  private static func build(
    package: URL,
    directory: URL,
    length: Int,
    config: Configuration,
    signature: String
  ) throws {
    let graph = try CoreMLProgram(package: package)
    let tensors = try readTensors(directory: directory, config: config)
    let network = PrefillNetwork(graph: graph, config: config, length: length, tensors: tensors)
    try network.construct()
    try graph.finish(signature: signature)
  }

  static func validateSplit(_ config: Configuration, length: Int) throws {
    try config.validate(length: length)
    guard config.modelType == "qwen2", config.quantization == nil,
      config.numHiddenLayers >= minimumSplitLayers, length == CoreMLPrefill.SplitModels.width
    else {
      throw Failure(
        "Use a 256-token split prefill with a floating-point Qwen2 checkpoint and at least two layers."
      )
    }
  }

  @available(macOS 15, *)
  private static func exportSplit(
    directory: URL,
    destination: URL,
    length: Int,
    config: Configuration,
    signature: String
  ) async throws -> URL {
    try validateSplit(config, length: length)
    let manager = FileManager.default
    let temporary = directory.appendingPathComponent(
      ".prefill-\(UUID().uuidString)",
      isDirectory: true
    )
    try manager.createDirectory(at: temporary, withIntermediateDirectories: false)
    defer { removeTemporaryItem(temporary) }
    let bundle = temporary.appendingPathComponent("bundle.swiftlmsplit", isDirectory: true)
    try manager.createDirectory(at: bundle, withIntermediateDirectories: false)
    let tensors = try readTensors(directory: directory, config: config)
    for stage in CoreMLPrefill.SplitStage.allCases {
      try Task.checkCancellation()
      let package = temporary.appendingPathComponent(stage.rawValue + ".mlpackage")
      let graph = try CoreMLProgram(package: package)
      try PrefillNetwork(graph: graph, config: config, length: length, tensors: tensors)
        .construct(stage: stage)
      try graph.finish(signature: stage.signature(signature))
      let compiled = try await MLModel.compileModel(at: package)
      defer { removeTemporaryItem(compiled) }
      try manager.moveItem(at: compiled, to: bundle.appendingPathComponent(stage.filename))
    }
    _ = try await CoreMLPrefill.SplitModels.load(bundle, config: config, signature: signature)
    guard try CoreMLPrefill.signature(directory: directory) == signature else {
      throw Failure("The checkpoint changed during split export.")
    }
    try Task.checkCancellation()
    try manager.moveItem(at: bundle, to: destination)
    log.notice("prefill.split_exported path=\(destination.path, privacy: .public)")
    return destination
  }

  private static func removeTemporaryItem(_ url: URL) {
    let manager = FileManager.default
    // A successful export already moved the compiled model to its destination.
    guard manager.fileExists(atPath: url.path) else { return }
    do {
      try manager.removeItem(at: url)
    } catch {
      log.error(
        "prefill.cleanup_failed path=\(url.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
    }
  }

  private static func readTensors(
    directory: URL, config: Configuration
  ) throws -> [String: MLXArray] {
    var tensors: [String: MLXArray] = [:]
    for file in try FileManager.default.contentsOfDirectory(
      at: directory,
      includingPropertiesForKeys: nil
    )
    where file.pathExtension == "safetensors" {
      let weights: [String: MLXArray]
      if config.qwen35 {
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: file)
        guard metadata["format"] == "mlx" else {
          throw Failure("Use converted MLX Qwen3.5 weights with prepared RMS normalization scales.")
        }
        weights = arrays
      } else {
        weights = try MLX.loadArrays(url: file)
      }
      try tensors.merge(weights) { _, _ in
        throw Failure("More than one shard supplies the same weight.")
      }
    }
    return tensors
  }
}
