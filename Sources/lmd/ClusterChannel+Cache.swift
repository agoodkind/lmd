//
//  ClusterChannel+Cache.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMBackend

private let log = AppLogger.logger(category: "ClusterCacheTransfer")

extension ClusterChannel {
  func exportCache(
    _ layout: LlamaPartitionCache, layers: Range<Int>, from session: LlamaPartition.Session
  ) throws {
    // The first prediction can end generation. EOF then skips the transfer entirely.
    guard let requested = try receive(Bool.self) else { return }
    guard requested else { throw ValidationError("Invalid prompt cache request.") }
    for layer in layers {
      let tensors = try session.exportCache(layer: layer)
      try send(LlamaPartitionCache.Header(layout: layout, layer: layer))
      try sendFrame(tensors.keys)
      try sendFrame(tensors.values)
    }
    log.info("cluster.cache_exported layers=\(layers.count, privacy: .public)")
  }

  func relayCache(
    _ layout: LlamaPartitionCache, layers: Range<Int>, to destination: ClusterChannel
  ) throws {
    try send(true)
    for layer in layers {
      let header = try receiveHeader(layout, layer: layer)
      try destination.send(header)
      let sizes = try layout.byteCounts(layer: layer)
      try destination.sendFrame(receiveTensor(bytes: sizes.first))
      try destination.sendFrame(receiveTensor(bytes: sizes.second))
    }
    log.info("cluster.cache_transferred layers=\(layers.count, privacy: .public)")
  }

  func restoreCache(_ layout: LlamaPartitionCache, into session: LlamaPartition.Session) throws {
    for layer in 0..<layout.layerCount {
      let header = try receiveHeader(layout, layer: layer)
      let sizes = try layout.byteCounts(layer: layer)
      try session.restoreCache(
        header,
        keys: receiveTensor(bytes: sizes.first),
        values: receiveTensor(bytes: sizes.second))
    }
    try send(true)
    log.info("cluster.cache_restored layers=\(layout.layerCount, privacy: .public)")
  }

  private func receiveHeader(
    _ layout: LlamaPartitionCache, layer: Int
  ) throws -> LlamaPartitionCache.Header {
    guard let header = try receive(LlamaPartitionCache.Header.self) else {
      throw ValidationError("Missing attention cache for layer \(layer).")
    }
    try layout.validate(header, layer: layer)
    return header
  }
}
