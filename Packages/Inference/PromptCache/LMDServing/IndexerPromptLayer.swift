//
//  IndexerPromptLayer.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

/// Reads and writes the model library's private Qwen4 indexer cache at one prompt boundary.
public final class IndexerPromptLayer: BaseKVCache {
  private static let indexerClass = "MLXLLM.Qwen4ExpIndexerKeyCache"
  private var indexer: any KVCache

  public init?(_ cache: any KVCache) {
    guard type(of: cache).serializedClassName == Self.indexerClass else { return nil }
    indexer = cache
    super.init()
  }

  override public var state: [MLXArray] {
    get { indexer.state }
    set { indexer.state = newValue }
  }

  override public func innerState() -> [MLXArray] { indexer.innerState() }
}
