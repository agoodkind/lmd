//
//  DFlashPrefix.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashPrefix")

/// Only the batch scheduler records and finalizes committed tokens for a row.
public protocol DFlashReplyRecorder: Sendable {
  var pageSize: Int { get }

  func bindCancel(_ cancel: @escaping @Sendable () -> Void)
  func record(cache: [KVCache], features: MLXArray, start: Int)
  func finish(cache: [KVCache], generated: [Int]) async
}

// MARK: - DFlashPrefix

/// The batcher pauses a row while its cache and target features are read or written together.
public struct DFlashPrefix: Sendable {
  public let boundary: Int
  public let featureWidth: Int
  public let reply: (any DFlashReplyRecorder)?
  private let loadPrefix: @Sendable ([KVCache]) async -> MLXArray?
  private let storePrefix: @Sendable ([KVCache], MLXArray) async -> Void

  @preconcurrency
  public init(
    boundary: Int,
    featureWidth: Int,
    reply: (any DFlashReplyRecorder)? = nil,
    restore: @escaping @Sendable ([KVCache]) async -> MLXArray?,
    save: @escaping @Sendable ([KVCache], MLXArray) async -> Void
  ) {
    self.boundary = boundary
    self.featureWidth = featureWidth
    self.reply = reply
    self.loadPrefix = restore
    self.storePrefix = save
  }

  func restore(_ cache: [KVCache]) async -> MLXArray? {
    await loadPrefix(cache)
  }

  func save(_ cache: [KVCache], features: MLXArray) async {
    await storePrefix(cache, features)
  }
}
