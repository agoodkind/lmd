//
//  RotatingKVCache+Reference.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

extension RotatingKVCache {
  public static func referenceSliding(
    generatedWindow: Int,
    parameters: GenerateParameters? = nil
  ) throws -> RotatingKVCache {
    if let parameters {
      guard parameters.maxKVSize == nil, try parameters.kvCachePlan() == .disabled else {
        throw ModelFactoryError.invalidConfiguration(
          "Use the native Unlimited-OCR reference cache."
        )
      }
    }
    guard generatedWindow > 0 else {
      throw KVCacheError(message: "Use a positive reference sliding window.")
    }
    let cache = RotatingKVCache(maxSize: generatedWindow)
    cache.usesReferenceWindow = true
    return cache
  }

  // Check every layer before reserving space. A failed bind must leave all layers empty.
  public static func bindReferencePrompt(in caches: [KVCache], tokens: Int) throws {
    let references = caches.compactMap { $0 as? RotatingKVCache }.filter(\.usesReferenceWindow)
    guard !references.isEmpty else { return }
    guard references.count == caches.count, tokens > 0,
      Set(references.map(ObjectIdentifier.init)).count == references.count,
      references.allSatisfy({ $0.canReserve(tokens) })
    else {
      throw KVCacheError(
        message: "Bind the complete prompt to empty reference caches for every layer."
      )
    }
    for cache in references { cache.reserveReferencePrefix(tokens) }
  }

  private func canReserve(_ tokens: Int) -> Bool {
    guard let window = referenceSlidingWindow else { return false }
    return offset == 0 && innerState().isEmpty && rewindCapacity == 0
      && window > 0 && window <= Int(Int32.max) - tokens
  }
}
