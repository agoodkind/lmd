//
//  Qwen2Configuration+OCR.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN

extension Qwen2Configuration {
  public init(
    hiddenSize: Int,
    hiddenLayers: Int,
    intermediateSize: Int,
    attentionHeads: Int,
    rmsNormEps: Float,
    vocabularySize: Int,
    kvHeads: Int,
    ropeTheta: Float,
    ropeTraditional: Bool,
    ropeScaling: [String: StringOrNumber]?,
    tieWordEmbeddings: Bool,
    attentionBias: Bool
  ) {
    self.hiddenSize = hiddenSize
    self.hiddenLayers = hiddenLayers
    self.intermediateSize = intermediateSize
    self.attentionHeads = attentionHeads
    self.rmsNormEps = rmsNormEps
    self.vocabularySize = vocabularySize
    self.kvHeads = kvHeads
    self.ropeTheta = ropeTheta
    self.ropeTraditional = ropeTraditional
    self.ropeScaling = ropeScaling
    self.tieWordEmbeddings = tieWordEmbeddings
    self.attentionBias = attentionBias
  }

  func attentionProjection(_ width: Int) -> Linear {
    Linear(hiddenSize, width, bias: attentionBias)
  }
}

// MARK: - Qwen2Model

extension Qwen2Model: FullAttentionModel {
  public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
    try fullAttentionCache(parameters)
  }

  public func tokenEmbeddings(_ tokens: MLXArray) -> MLXArray {
    model.embedTokens(tokens)
  }

  public func prefill(embeddings: MLXArray, cache: [KVCache]?) -> MLXArray {
    let hidden = model.forward(embeddings, cache: cache, gather: true, embedded: true)
    return nextTokenVocabularyProjection(hidden, head: lmHead, embedding: model.embedTokens)
  }
}
