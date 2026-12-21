//
//  ModelCatalog+GGUF.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDGGUF
import MLXLLM
import SwiftLMCore

private let log = AppLogger.logger(category: "GGUFVariants")
private let signposter = AppLogger.signposter(category: "Performance")

// MARK: - ModelCatalog

extension ModelCatalog {
  public static func validateVisionPair(at url: URL) throws {
    _ = try GGUFVisionCheckpoint(url: url)
  }

  /// The first file identifies a single model or a complete set of shards.
  public struct GGUFVariant: Sendable {
    public let firstPath: String
    public var partCount: Int { shardURLs.count }
    let shardURLs: [URL]

    func descriptor() throws -> ModelDescriptor {
      let file = URL(fileURLWithPath: firstPath)
      let beforeInspection = ModelCatalog.checkpointStamp(shards: shardURLs)
      let metadata = try GGUFModelInfo.inspect(url: file)
      let capabilities: ModelCapabilities
      if metadata.projectorURL != nil {
        capabilities = ModelCapabilities(
          vision: true, video: true, videoSamplingFPS: ModelCatalog.qwenFamilySamplingFPS())
      } else {
        capabilities = .textOnly
      }
      var model = ModelDescriptor(
        id: firstPath,
        displayName: file.deletingPathExtension().lastPathComponent,
        path: firstPath,
        sizeBytes: metadata.weightBytes,
        capabilities: capabilities
      )
      // These architectures use only the text archive even when a projector is present.
      let textArchitectures = ["llama", "qwen2", "qwen3"]
      if let beforeInspection, textArchitectures.contains(metadata.architecture),
        metadata.projectorURL == nil,
        shardURLs == metadata.textShardURLs,
        beforeInspection == ModelCatalog.checkpointStamp(shards: shardURLs)
      {
        model.checkpointRevision = beforeInspection
      }
      return model
    }
  }

  /// GGUF repositories can contain several quantizations without a config file.
  /// Only variants with a compatible tokenizer and tensor layout can serve chat.
  public func ggufVariants() -> [GGUFVariant] {
    let interval = signposter.beginInterval("catalog.gguf", id: signposter.makeSignpostID())
    defer { signposter.endInterval("catalog.gguf", interval) }
    var variants: [GGUFVariant] = []
    for root in roots {
      let directory = URL(fileURLWithPath: root)
      guard
        let files = fileManager.enumerator(
          at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
      else { continue }
      for case let file as URL in files where file.pathExtension.lowercased() == "gguf" {
        if let variant = ggufVariant(at: file) {
          variants.append(variant)
        }
      }
    }
    return variants.sorted { $0.firstPath < $1.firstPath }
  }

  func ggufModels() -> [ModelDescriptor] {
    ggufVariants().compactMap { variant in
      do {
        return try variant.descriptor()
      } catch {
        log.info(
          "catalog.gguf_unavailable path=\(variant.firstPath, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
        )
        return nil
      }
    }
  }

  func ggufVariant(at file: URL) -> GGUFVariant? {
    let name = file.deletingPathExtension().lastPathComponent
    guard !GGUFVisionPair.isProjector(file.lastPathComponent), Self.isWeightFile(file) else {
      return nil
    }
    guard let split = name.wholeMatch(of: #/(.+)-([0-9]{5})-of-([0-9]{5})/#) else {
      return GGUFVariant(firstPath: file.path, shardURLs: [file])
    }
    guard split.2 == "00001", let count = Int(split.3), count > 0 else { return nil }
    var shardURLs = [file]
    for index in 1..<count {
      let number = String(format: "%05d", index + 1)
      let part = "\(split.1)-\(number)-of-\(split.3).\(file.pathExtension)"
      let shardURL = file.deletingLastPathComponent().appendingPathComponent(part)
      guard Self.isWeightFile(shardURL) else { return nil }
      shardURLs.append(shardURL)
    }
    return GGUFVariant(firstPath: file.path, shardURLs: shardURLs)
  }

  static func isWeightFile(_ file: URL) -> Bool {
    let resolved = file.resolvingSymlinksInPath()
    do {
      let values = try resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      return values.isRegularFile == true && (values.fileSize ?? 0) > 0
    } catch {
      log.error(
        "catalog.unreadable_file path=\(file.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
      return false
    }
  }
}
