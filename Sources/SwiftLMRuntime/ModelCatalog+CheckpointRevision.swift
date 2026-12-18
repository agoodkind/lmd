//
//  ModelCatalog+CheckpointRevision.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Darwin
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "CheckpointRevision")

extension ModelCatalog {
  func checkpointRevision(for model: ModelDescriptor) -> String? {
    guard model.kind == .chat, !model.path.lowercased().hasSuffix(".gguf") else { return nil }
    let root = URL(fileURLWithPath: model.path, isDirectory: true)
    var complete = true
    guard
      let files = fileManager.enumerator(
        at: root,
        includingPropertiesForKeys: nil,
        options: [.skipsHiddenFiles, .skipsPackageDescendants],
        errorHandler: { _, _ in
          complete = false
          return false
        })
    else { return nil }

    let checkpointExtensions: Set<String> = ["json", "safetensors", "npz", "bin", "pth", "gguf"]
    let maximumEntries = 50_000
    var stamps: [String] = []
    for (index, entry) in files.enumerated() {
      guard index < maximumEntries else { return nil }
      guard let url = entry as? URL, checkpointExtensions.contains(url.pathExtension.lowercased())
      else { continue }
      guard let stamp = Self.checkpointStamp(url.path) else {
        log.debug("catalog.checkpoint_revision_unavailable path=\(url.path, privacy: .public)")
        return nil
      }
      stamps.append(stamp)
    }
    guard complete, !stamps.isEmpty else { return nil }

    var digest = SHA256()
    for stamp in stamps.sorted() {
      digest.update(data: Data(stamp.utf8))
    }
    return digest.finalize().description
  }

  static func checkpointStamp(shards: [URL]) -> String? {
    var revision = ""
    for shard in shards {
      guard let stamp = checkpointStamp(shard.path) else { return nil }
      revision += stamp
    }
    return revision
  }

  private static func checkpointStamp(_ path: String) -> String? {
    var info = stat()
    guard stat(path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
    return [
      path, String(info.st_dev), String(info.st_ino), String(info.st_size),
      String(info.st_mtimespec.tv_sec), String(info.st_mtimespec.tv_nsec),
      String(info.st_ctimespec.tv_sec), String(info.st_ctimespec.tv_nsec),
    ].joined(separator: "\0") + "\0"
  }
}
