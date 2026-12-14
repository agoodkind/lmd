//
//  ModelLoadConfig+LoRA.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLLM
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "AdapterLoad")
private let signposter = AppLogger.signposter(category: "Performance")

extension ModelLoadConfig {
  private struct InvalidAdapter: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
      errorDescription = message
    }
  }

  public mutating func resolveAdapter(for model: ModelDescriptor) throws {
    guard var chat else { return }
    guard let path = chat.adapter else {
      if chat.adapterDigest != nil { throw InvalidAdapter("Specify an adapter directory.") }
      return
    }
    guard model.kind == .chat, path.hasPrefix("/"), chat.draftModel == nil,
      chat.speculation == nil, !chat.streamExperts, (chat.prefillBackend ?? .mlx) == .mlx
    else {
      throw InvalidAdapter("Choose an absolute adapter directory and ordinary MLX generation.")
    }
    let span = signposter.beginInterval("adapter.inspect", id: signposter.makeSignpostID())
    defer { signposter.endInterval("adapter.inspect", span) }
    let revision = try LocalLoRAAdapter.inspect(directory: URL(fileURLWithPath: path))
    if let expected = chat.adapterDigest, expected != revision.digest {
      throw InvalidAdapter("The adapter revision changed. Reload it with the current digest.")
    }
    let target = URL(fileURLWithPath: model.path)
    if target.pathExtension.lowercased() == "gguf" {
      try GGUFModelInfo.validateAdapter(revision, at: target)
    } else {
      try revision.validateTarget(directory: target)
    }
    let padding = try ChatMemoryEstimate.allocatorPadding(
      revision.bufferSizes, pageSize: Int64(getpagesize()))
    let bytes = try ChatMemoryEstimate.sum(revision.weightBytes, padding)
    if adapterBytes == bytes, chat.adapterDigest == revision.digest { return }
    _ = try ChatMemoryEstimate.sum(model.sizeBytes, bytes)
    if var estimate = memoryEstimate {
      try estimate.includeAdapter(revision, bytes: bytes, step: chat.prefillSize)
      memoryEstimate = estimate
    }
    chat.adapter = revision.directory.path
    chat.adapterDigest = revision.digest
    self.chat = chat
    adapterBytes = bytes
    log.info("adapter.inspected bytes=\(bytes, privacy: .public)")
  }
}

// MARK: - ChatMemoryEstimate

extension ChatMemoryEstimate {
  mutating func includeAdapter(
    _ adapter: LocalLoRAAdapter, bytes: Int64, step: Int?
  ) throws {
    let length = step ?? Limits.defaultPrefill
    let rows = min(contextLength ?? length, length)
    let peak = max(prefillBytes, decodeBytes)
    let loading = try Self.sum(
      modelBytes, allocatorPaddingBytes ?? 0, bytes, adapter.largestShardBytes)
    let prefill = try adapter.workspaceBytes(tokens: Self.product(Int64(rows), Int64(parallel)))
    let decode = try adapter.workspaceBytes(tokens: Int64(parallel))
    prefillBytes = try Self.sum(prefillBytes, prefill)
    decodeBytes = try Self.sum(decodeBytes, decode)
    let inference = try Self.sum(totalBytes - peak, bytes, max(prefillBytes, decodeBytes))
    totalBytes = max(loading, inference)
    adapterBytes = bytes
  }
}
