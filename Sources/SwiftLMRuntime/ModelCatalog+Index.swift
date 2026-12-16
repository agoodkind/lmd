//
//  ModelCatalog+Index.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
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

  private func isAvailable(_ model: ModelDescriptor) -> Bool {
    if model.path.lowercased().hasSuffix(".gguf") {
      return ggufVariant(at: URL(fileURLWithPath: model.path)) != nil
    }
    return fileManager.fileExists(atPath: "\(model.path)/config.json")
      && Self.hasWeightFiles(in: model.path, fileManager: fileManager)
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
        catalog.isAvailable(model)
      {
        return model
      }
      refresh()
      return find(id: id) ?? aliasID.flatMap { find(id: $0) }
    }
  }
}
