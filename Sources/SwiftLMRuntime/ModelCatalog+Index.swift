//
//  ModelCatalog+Index.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ModelCatalogIndex")

// MARK: - ModelCatalog

extension ModelCatalog {
  public static func matches(_ model: ModelDescriptor, id: String) -> Bool {
    model.id == id || model.slug == id || model.path == id || model.displayName == id
  }

  public static func hasSafetensors(in path: String) throws -> Bool {
    let directory = URL(fileURLWithPath: path, isDirectory: true)
    let files = try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil)
    return files.contains { $0.pathExtension == "safetensors" && isWeightFile($0) }
  }

  /// SwiftLM selects the first existing file, even if that file cannot load.
  public static func hasDFlashWeights(in path: String, fileManager: FileManager = .default) -> Bool
  {
    guard !path.lowercased().hasSuffix(".gguf") else { return false }
    let directory = URL(fileURLWithPath: path, isDirectory: true)
    for name in ["weights.safetensors", "model.safetensors"] {
      let file = directory.appendingPathComponent(name)
      if fileManager.fileExists(atPath: file.path) {
        return isWeightFile(file) && fileManager.isReadableFile(atPath: file.path)
      }
    }
    return false
  }

  /// The target geometry selects the mask even when the draft uses a local alias.
  public static func validateDFlash2Mask(
    in directory: String, for target: ModelDescriptor, configuration: Data? = nil
  ) throws {
    let gguf = try configuration ?? ChatMemoryEstimate.configuration(target)
    guard try ChatMemoryEstimate.Model.read(gguf).moeDraft(gguf) == .ornith else { return }
    let file = URL(fileURLWithPath: directory).appendingPathComponent("mask_embedding.safetensors")
    try validateOrnithMask(at: file)
  }

  private static func validateOrnithMask(at file: URL) throws {
    let width = Int(ChatMemoryEstimate.DraftMetadata.ornithMaskWidth)
    let bytes = width * MemoryLayout<UInt16>.stride
    let invalid = ChatMemoryEstimate.EstimationError.invalid(
      "Provide mask_embedding.safetensors with one BF16 mask_embedding vector of 3,072 elements.")
    guard isWeightFile(file), FileManager.default.isReadableFile(atPath: file.path) else {
      throw invalid
    }
    let header = try ChatMemoryEstimate.safetensorHeader(file)
    var tensors = try JSONDecoder().decode([String: JSONValue].self, from: header.data)
    tensors.removeValue(forKey: "__metadata__")
    guard header.payloadBytes == UInt64(bytes), tensors.count == 1,
      case .object(let row) = tensors["mask_embedding"], row["dtype"] == .string("BF16"),
      row["shape"] == .array([.int(width)]),
      row["data_offsets"] == .array([.int(0), .int(bytes)])
    else { throw invalid }
  }

  public static func validateExplicitNativeDFlash2(
    _ draft: ModelDescriptor, for target: ModelDescriptor
  ) throws {
    let targetConfig = try ChatMemoryEstimate.configuration(target)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let family = try decoder.decode(ChatMemoryEstimate.Discriminator.self, from: targetConfig)
    if family.modelType == "qwen4_exp" {
      let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: targetConfig)
      guard config.explicitNativeDFlash2ContextLength != nil else { return }
    } else {
      guard try Qwen35MoEDraft.supportsExplicitNativeTarget(targetConfig) else { return }
    }
    let draftURL = URL(fileURLWithPath: draft.path, isDirectory: true)
    let targetURL = URL(fileURLWithPath: target.path, isDirectory: true)
    let configuration = try ChatMemoryEstimate.configuration(draft)
    let settings = try decoder.decode(ChatMemoryEstimate.DraftMetadata.self, from: configuration)
    let mask = settings.dflashConfig.maskTokenId
    let tokenizer = try decoder.decode(
      LocalMaskTokenizer.self,
      from: Data(contentsOf: targetURL.appending(component: "tokenizer.json")))
    let marker = Qwen35MoEDraft.explicitMaskToken
    let candidates = tokenizer.addedTokens.filter { $0.id == mask || $0.content == marker }
    let sidecar = draftURL.appending(component: "mask_embedding.safetensors")
    guard candidates.count == 1, let token = candidates.first,
      token.id == mask, token.content == marker, token.special
    else {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Use one special <|mask|> token in the target tokenizer.")
    }
    if settings.dflashConfig.maskSource == .sidecar {
      let maskWidth = ChatMemoryEstimate.DraftMetadata.ornithMaskWidth
      guard family.modelType == "qwen3_5_moe",
        try ChatMemoryEstimate.Model.read(targetConfig).hiddenSize == maskWidth
      else {
        throw ChatMemoryEstimate.EstimationError.invalid(
          "A declared mask sidecar requires an explicit native MoE target of width 3072.")
      }
      try validateOrnithMask(at: sidecar)
    } else if FileManager.default.fileExists(atPath: sidecar.path) {
      throw ChatMemoryEstimate.EstimationError.invalid(
        "Set dflash_config.mask_source to sidecar before supplying mask_embedding.safetensors.")
    }
    try validateExplicitDraftProjections(in: draftURL, metadata: configuration, settings: settings)
  }

  private struct LocalMaskTokenizer: Decodable {
    struct Token: Decodable {
      let id: Int64
      let content: String
      let special: Bool
    }

    let addedTokens: [Token]
  }

  private static func validateExplicitDraftProjections(
    in directory: URL, metadata: Data, settings: ChatMemoryEstimate.DraftMetadata
  ) throws {
    let invalid = ChatMemoryEstimate.EstimationError.invalid(
      "Check the explicit DFlash2 projection and selector tensor shapes.")
    let draft = try ChatMemoryEstimate.Model.read(metadata, dflash: true)
    let features = settings.dflashConfig
    guard let taps = draft.dflashConfig?.targetLayerIds, !taps.isEmpty,
      let rank = features.selectorRank, rank > 0
    else { throw invalid }
    let (inputWidth, overflow) = draft.hiddenSize.multipliedReportingOverflow(by: Int64(taps.count))
    guard !overflow, draft.hiddenSize > 0, draft.vocabSize > 0 else { throw invalid }
    let required = [
      "fc.weight": [draft.hiddenSize, inputWidth],
      "hidden_norm.weight": [draft.hiddenSize],
      "norm.weight": [draft.hiddenSize],
      "candidate_selector.hidden_projection.weight": [rank, draft.hiddenSize],
    ]
    let files = ["weights.safetensors", "model.safetensors"].map { name in
      directory.appending(component: name)
    }
    guard let file = files.first(where: { FileManager.default.fileExists(atPath: $0.path) })
    else { throw invalid }
    let header = try ChatMemoryEstimate.safetensorHeader(file)
    let tensors = try JSONDecoder().decode([String: JSONValue].self, from: header.data)
    func matches(_ candidate: JSONValue?, _ shape: [Int64]) -> Bool {
      guard case .object(let tensor) = candidate, case .string(let type) = tensor["dtype"],
        ["F16", "BF16", "F32"].contains(type)
      else { return false }
      return tensor["shape"] == .array(shape.map { .int(Int($0)) })
    }
    guard required.allSatisfy({ matches(tensors[$0.key], $0.value) })
    else { throw invalid }
    for name in ["predecessor_codebook", "successor_codebook"] {
      let key = "candidate_selector." + name
      let shape = [draft.vocabSize, rank]
      guard matches(tensors[key] ?? tensors[key + ".weight"], shape) else { throw invalid }
    }
  }

  private func isCurrent(_ model: ModelDescriptor) -> Bool {
    if model.path.lowercased().hasSuffix(".gguf") {
      guard let variant = ggufVariant(at: URL(fileURLWithPath: model.path)) else { return false }
      guard let revision = model.checkpointRevision else { return true }
      return revision == Self.checkpointStamp(shards: variant.shardURLs)
    }
    return fileManager.fileExists(atPath: "\(model.path)/config.json")
      && Self.hasWeightFiles(in: model.path, fileManager: fileManager)
      && model.checkpointRevision == checkpointRevision(for: model)
  }

  /// Keep one snapshot per broker. A lookup checks the selected directory
  /// before it reuses the descriptor, since the CLI can delete models directly.
  public struct Index {
    private let catalog: ModelCatalog
    public private(set) var models: [ModelDescriptor]
    public var roots: [String] { catalog.roots }

    public init(catalog: ModelCatalog) {
      self.catalog = catalog
      self.models = catalog.allModels()
    }

    @discardableResult
    public mutating func refresh() -> [ModelDescriptor] {
      models = catalog.allModels()
      let count = models.count
      log.info("catalog.refreshed count=\(count, privacy: .public)")
      return models
    }

    public func find(id: String) -> ModelDescriptor? {
      models.first { ModelCatalog.matches($0, id: id) }
    }

    public mutating func resolve(id: String, aliasID: String? = nil) -> ModelDescriptor? {
      if let model = find(id: id) ?? aliasID.flatMap({ find(id: $0) }),
        catalog.isCurrent(model)
      {
        return model
      }
      refresh()
      return find(id: id) ?? aliasID.flatMap { find(id: $0) }
    }
  }
}
