//
//  VisionPrompt.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CryptoKit
import Foundation
import LMDServing
import MLX
import MLXLMCommon
import MLXVLM

private let log = AppLogger.logger(category: "VisionPrompt")

/// A continuation can reuse the rotary delta only after the last visual feature.
struct VisionPrompt {
  static let prefix = PromptCacheEntry.visionPrefix
  let scope: PromptCacheScope
  let mediaEnd: Int

  private struct Tensor: Encodable {
    let shape: [Int]
    let dtype: String
    let digest: Data

    init(_ array: MLXArray) {
      shape = array.shape
      dtype = String(describing: array.dtype)
      digest = withExtendedLifetime(array) {
        Data(SHA256.hash(data: array.asData(access: .noCopyIfContiguous).data))
      }
    }
  }

  private struct Media: Encodable {
    let pixels: Tensor
    let positions: Tensor?
    let grid: [[Int]]?

    init(_ pixels: MLXArray, _ positions: MLXArray?, _ frames: [THW]?) {
      self.pixels = Tensor(pixels)
      self.positions = positions.map(Tensor.init)
      grid = frames?.map { [$0.t, $0.h, $0.w] }
    }
  }

  private struct Identity: Encodable {
    let decoder: String
    let salt: String?
    let image: Media?
    let video: Media?
    let prefix: [Int]
  }

  init?(model: any BatchedVisionDecoder, input: LMInput, tokens: [Int], scope: PromptCacheScope)
    throws
  {
    guard input.image != nil || input.video != nil else { return nil }
    let ids = model.visionTokenIDs
    guard let last = tokens.lastIndex(where: ids.contains), last + 1 < tokens.count else {
      return nil
    }
    mediaEnd = last + 1
    let identity = Identity(
      decoder: String(reflecting: type(of: model)),
      salt: scope.digest,
      image: input.image.map { Media($0.pixels, $0.positionIds, $0.frames) },
      video: input.video.map { Media($0.pixels, $0.positionIds, $0.frames) },
      prefix: Array(tokens[...last]))
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let digest = Data(SHA256.hash(data: try encoder.encode(identity))).base64EncodedString()
    self.scope = PromptCacheScope(digest: Self.prefix + digest, generation: scope.generation)
  }

  struct Prepared {
    let output: LMOutput
    let cache: [KVCache]
    let reply: (scope: PromptCacheScope, delta: Int)?
  }

  struct Preparation {
    let input: LMInput
    let tokens: [Int]
    let model: any BatchedVisionDecoder
    let cache: [KVCache]
    let prefill: PrefillParameters
    let store: PromptCache
    let requestScope: PromptCacheScope?
    let slot: GenerationSlot
    let turbo: TurboKVPrecision?

    func prepare() async throws -> Prepared? {
      try Task.checkCancellation()
      let current: PromptCacheScope
      if let requestScope { current = requestScope } else { current = await store.scope(for: nil) }
      let prompt = try VisionPrompt(model: model, input: input, tokens: tokens, scope: current)
      var layers = cache
      let packed = turbo != nil && tokens.count > TurboKVPrecision.compressionStart
      let lookup = lookupCache(compressed: packed && prompt != nil)
      var remainder = input
      var state: LMOutput.State?
      var reused = 0
      var exact = false
      if let prompt,
        let saved = await store.restoreSnapshot(
          newTokens: tokens, into: lookup, scope: prompt.scope, prefill: slot.prefill)
      {
        layers = lookup
        guard let delta = saved.visionDelta, let offset = Int32(exactly: delta),
          saved.count >= prompt.mediaEnd
        else { return nil }
        exact = saved.count == tokens.count
        reused = saved.count
        if exact {
          // Replay the last text token to compute the first output distribution.
          guard trimPromptCache(layers, numTokens: 1) == 1 else { return nil }
          reused -= 1
        }
        guard layers.allSatisfy({ $0.offset == reused }) else { return nil }
        var restored = LMOutput.State()
        restored[model.visionDeltaKey] = MLXArray([offset])
        state = restored
        let text = input.text.tokens.reshaped(1, tokens.count)
        remainder = LMInput(tokens: text[0..., reused...])
      }
      try Task.checkCancellation()
      prefill.prefix?(reused)
      let prepared = try model.prepare(remainder, cache: layers, state: state, prefill: prefill)
      guard case .logits(let output) = prepared else { return nil }
      try Task.checkCancellation()
      if let turbo, packed {
        turbo.pack(&layers)
      }
      return await save(prompt, output: output, cache: layers, exact: exact)
    }

    private func lookupCache(compressed: Bool) -> [KVCache] {
      let protectedWidth = 64
      let groupSize = 32
      var lookup = self.cache
      if let turbo, compressed {
        turbo.prepare(&lookup, start: -1)
        if let provider = model as? any KVCacheDimensionProvider,
          case .compressed(let width) = provider.kvCacheStart,
          !width.isMultiple(of: protectedWidth), width.isMultiple(of: groupSize)
        {
          for index in lookup.indices where lookup[index] is QuantizedKVCache {
            lookup[index] = QuantizedKVCache(groupSize: groupSize, bits: UInt8.bitWidth)
          }
        }
      }

      return lookup
    }

    private func save(_ prompt: VisionPrompt?, output: LMOutput, cache: [KVCache], exact: Bool)
      async -> Prepared
    {
      guard let prompt, let delta = output.state?[model.visionDeltaKey],
        delta.size == 1, cache.allSatisfy({ $0.offset == tokens.count })
      else { return Prepared(output: output, cache: cache, reply: nil) }
      let offset = delta.item(Int.self)
      guard (-tokens.count...0).contains(offset), Int32(exactly: offset) != nil else {
        return Prepared(output: output, cache: cache, reply: nil)
      }
      // An exact reply match can extend a shorter prompt. Save the new base for its next reply.
      if !exact || slot.prefill.replayedReply {
        await store.save(tokens: tokens, cache: cache, scope: prompt.scope, visionDelta: offset)
      }
      return Prepared(output: output, cache: cache, reply: (prompt.scope, offset))
    }
  }
}

// MARK: - BatchedVisionDecoder

/// Each prompt keeps its own position adjustment while the cache advances.
protocol BatchedVisionDecoder: VLMModel {
  /// Each token in this set consumes a visual feature during prefill.
  var visionTokenIDs: Set<Int> { get }
  /// Text continuations reuse the rotary delta from the preceding visual prompt.
  var visionDeltaKey: LMOutput.Key<MLXArray> { get }

  /// Decode one token per row after independently preparing each multimodal prompt.
  func decodeBatch(
    _ tokens: MLXArray, cache: [KVCache], positions: MLXArray
  ) -> MLXArray
}

// MARK: - BatchedVisionDecoder

extension BatchedVisionDecoder {
  func decodeBatch(_ tokens: MLXArray, cache: [KVCache], offsets: [Int], states: [LMOutput.State?])
    -> MLXArray
  {
    let axes = 3
    let deltas = states.map { state in
      (state?[visionDeltaKey] ?? MLXArray(0)).asType(.int32).reshaped(1)
    }
    let positions = MLXArray(offsets.map(Int32.init)) + concatenated(deltas)
    let indices = broadcast(positions.reshaped(1, offsets.count, 1), to: [axes, offsets.count, 1])
    return decodeBatch(tokens, cache: cache, positions: indices)
  }
}

// MARK: - Qwen25VL

extension Qwen25VL: BatchedVisionDecoder {
  var visionTokenIDs: Set<Int> {
    [config.baseConfiguration.imageTokenId, config.baseConfiguration.videoTokenId]
  }
}

// MARK: - Qwen3VL

extension Qwen3VL: BatchedVisionDecoder {
  var visionTokenIDs: Set<Int> { [config.imageTokenIndex, config.videoTokenIndex] }
}
