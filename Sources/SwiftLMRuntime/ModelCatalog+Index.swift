//
//  ModelCatalog+Index.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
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
    let width = 3_072
    let bytes = width * MemoryLayout<UInt16>.stride
    let invalid = ChatMemoryEstimate.EstimationError.invalid(
      "Provide mask_embedding.safetensors with one BF16 mask_embedding vector of 3,072 elements.")
    guard isWeightFile(file), FileManager.default.isReadableFile(atPath: file.path) else {
      throw invalid
    }
    let header = try ChatMemoryEstimate.safetensorHeader(file)
    var tensors = try JSONDecoder().decode([String: [String: JSONValue]].self, from: header.data)
    tensors.removeValue(forKey: "__metadata__")
    guard header.payloadBytes == UInt64(bytes), tensors.count == 1,
      let row = tensors["mask_embedding"], row["dtype"] == .string("BF16"),
      row["shape"] == .array([.int(width)]),
      row["data_offsets"] == .array([.int(0), .int(bytes)])
    else { throw invalid }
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
