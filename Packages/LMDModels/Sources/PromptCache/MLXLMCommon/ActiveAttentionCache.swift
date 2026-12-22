//
//  ActiveAttentionCache.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

public protocol ActiveAttentionStorage: Sendable, Identifiable<ObjectIdentifier> {
  var failed: Bool { get }

  func check() throws
  func checkOpen() throws
  func makeLayers(for model: any LanguageModel & KVCacheDimensionProvider) -> [KVCache]
}

// MARK: - ActiveAttentionLayer

public protocol ActiveAttentionLayer: KVCacheAttentionProtocol where Self: BaseKVCache {
  var store: any ActiveAttentionStorage { get }

  func protectTail(_ count: Int)
  func validateLayers(_ cache: [KVCache], model: (any LanguageModel)?, position: Int?) throws
}

// MARK: - ActiveAttentionCache

package enum ActiveAttentionCache {
  private static func contains(_ cache: [KVCache]) -> Bool {
    cache.contains { entry in
      if let pair = entry as? CacheList { return contains(pair.children) }
      return entry is any ActiveAttentionLayer
    }
  }

  static func protectDraft(main: KVCacheStorage, draft: KVCacheStorage, proposals: Int) throws {
    let maximumProposals = 4
    guard (1...maximumProposals).contains(proposals), main.processedTokenCount == 0,
      let targetLayer = main.cache.first as? any ActiveAttentionLayer,
      let draftLayer = draft.cache.first as? any ActiveAttentionLayer,
      targetLayer !== draftLayer
    else {
      throw KVCacheError(message: "Use fresh, independent SSD caches and one to four proposals.")
    }
    for case let layer as any ActiveAttentionLayer in main.cache + draft.cache {
      layer.protectTail(proposals)
    }
  }

  package static func validate(
    _ cache: [KVCache],
    storeID: ObjectIdentifier?,
    model: (any LanguageModel)? = nil,
    position: Int? = nil
  ) throws {
    guard let storeID else {
      if contains(cache) {
        throw KVCacheError(message: "Supply the active SSD store for every cache layer.")
      }
      return
    }
    guard let first = cache.first as? any ActiveAttentionLayer,
      first.store.id == storeID
    else {
      throw KVCacheError(message: "Use all active SSD layers in order from this request and model.")
    }
    try first.validateLayers(cache, model: model, position: position)
  }
}
