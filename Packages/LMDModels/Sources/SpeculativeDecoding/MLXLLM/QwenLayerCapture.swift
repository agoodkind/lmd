//
//  QwenLayerCapture.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

private protocol QwenLayerCapture {}

// MARK: - QwenLayerCapture

extension QwenLayerCapture {
  // The compiled decoder returns only the last layer. Drafts need the requested intermediate rows.
  func collect(
    _ layerIDs: Set<Int>,
    forward: (@escaping (Int, MLXArray) -> Void) -> MLXArray
  ) -> (MLXArray, [Int: MLXArray]) {
    var captured = [Int: MLXArray]()
    let output = forward { index, hidden in
      if layerIDs.contains(index) { captured[index] = hidden }
    }
    return (output, captured)
  }
}

// MARK: - LlamaModelInner

extension LlamaModelInner: QwenLayerCapture {
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache?]?, captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    collect(captureLayerIDs) { capture in
      forward(inputs, cache: cache, gather: true, capture: capture)
    }
  }
}

// MARK: - Qwen3ModelInner

extension Qwen3ModelInner: QwenLayerCapture {
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache?]?, captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    collect(captureLayerIDs) { capture in
      forward(inputs, cache: cache, gather: true, capture: capture)
    }
  }
}

// MARK: - Qwen3MoEModelInner

extension Qwen3MoEModelInner: QwenLayerCapture {
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache?]?, captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    collect(captureLayerIDs) { capture in
      forward(inputs, cache: cache, gather: true, capture: capture)
    }
  }
}

// MARK: - Qwen35TextModelInner

extension Qwen35TextModelInner: QwenLayerCapture {
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache?]?, captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    collect(captureLayerIDs) { capture in
      forward(inputs, cache: cache, applyFinalNorm: true, capture: capture)
    }
  }
}

// MARK: - Qwen3NextModelInner

extension Qwen3NextModelInner: QwenLayerCapture {
  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache?]?, captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    collect(captureLayerIDs) { capture in
      forward(inputs, cache: cache, useCompiledDecode: false, capture: capture)
    }
  }
}

// MARK: - Qwen35TextModel

extension Qwen35TextModel: MTPPromptProjectionModel {
  /// Draft verification needs every row. Prompt processing can project fewer rows.
  public func promptProjectionInput(_ hidden: MLXArray) -> MLXArray {
    promptVocabularyProjectionInput(
      hidden, projection: lmHead ?? model.embedTokens, vocabularySize: vocabularySize)
  }
}

// MARK: - Qwen35Model

extension Qwen35Model: MTPPromptProjectionModel {}

// MARK: - Qwen4ExpModel

extension Qwen4ExpModel: QwenLayerCapture {
  public func embedTokens(_ ids: MLXArray) -> MLXArray { qwen4ExpModel.embedTokens(ids) }

  public func projectLogits(_ hidden: MLXArray) -> MLXArray {
    qwen4ExpLMHead?(hidden) ?? qwen4ExpModel.embedTokens.asLinear(hidden)
  }

  public func callCapturing(
    _ inputs: MLXArray, cache: [KVCache], captureLayerIDs: Set<Int>
  ) -> (MLXArray, [Int: MLXArray]) {
    let (hidden, features) = collect(captureLayerIDs) { capture in
      qwen4ExpModel.forward(inputs, cache: cache) { index, streams in
        // Flash-Next reserves index zero for token embeddings.
        capture(index + 1, streams)
      }.mixed
    }
    let streamAxis = -2
    let averaged = features.mapValues { streams in
      let rows = streams.reshaped(inputs.dim(0), inputs.dim(1), configuration.hcCount, -1)
      return rows.mean(axis: streamAxis)
    }
    return (hidden, averaged)
  }
}
