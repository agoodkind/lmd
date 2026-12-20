//
//  DFlashPrompt.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import DFlash
import Foundation
import LMDServing
import MLX
import MLXLMCommon

private let log = AppLogger.logger(category: "DFlashPrompt")

struct DFlashPrompt: Sendable {
  let prefix: DFlashPrefix
  let reply: DFlashReply

  init(
    store: PromptCache,
    scope: PromptCacheScope,
    prompt: [Int],
    boundary: Int,
    draft: DFlashDraftModel,
    prefill: PrefillState
  ) {
    // The draft consumes raw target activations in the configured layer order.
    let layers = draft.targetLayerIDs.map(String.init).joined(separator: ",")
    let identity = Data("\(scope.digest ?? ""):\(layers)".utf8)
    let hash = SHA256.hash(data: identity).map { String(format: "%02x", $0) }.joined()
    let width = draft.captureWidth
    let key = PromptCacheScope(digest: "dflash2:\(width):\(hash)", generation: scope.generation)
    reply = DFlashReply(
      store: store, scope: key, prompt: prompt, boundary: boundary, prefill: prefill)
    prefix = DFlashPrefix(
      boundary: boundary,
      featureWidth: width,
      reply: reply,
      restore: { cache in
        guard let state = Qwen4PromptState(cache) else { return nil }
        guard
          let features = await store.restoreDFlash(
            tokens: prompt, limit: boundary, into: state.layers, scope: key, prefill: prefill)
        else { return nil }
        state.synchronize(position: features.dim(1))
        if features.dim(1) == boundary, prefill.replayedReply {
          await store.save(
            tokens: Array(prompt.prefix(boundary)),
            cache: state.layers,
            allowRecurrent: true,
            resumedFrom: boundary,
            scope: key,
            features: features)
        }
        return features
      },
      save: { cache, features in
        guard !Task.isCancelled, let state = Qwen4PromptState(cache),
          state.layers.allSatisfy({ $0.offset == boundary }),
          features.shape == [1, boundary, width]
        else { return }
        await store.save(
          tokens: Array(prompt.prefix(boundary)),
          cache: state.layers,
          allowRecurrent: true,
          resumedFrom: prefill.reuse.cachedTokens,
          scope: key,
          features: features)
      })
  }
}
