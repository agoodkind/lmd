//
//  GGUFRowEmbedding.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import LMDGGUF
import LMDWeights
import MLX
import MLXLMCommon
import MLXNN

extension GGUFModelWeights {
  func install(in model: Module, rotation: GGUFHadamard? = nil) throws {
    if !replacements.isEmpty {
      try replaceModules(replacements, in: model)
      model.invalidateCompiledTraces()
    }
    var parameters = weights
    if let rotation {
      try rotation.substitute(in: model, bits: bits, weights: &parameters, vectors: vectors)
    } else {
      quantize(model: model) { path, _ in
        guard let width = bits[path] else { return nil }
        return (Self.groupSize, width, .affine)
      }
    }
    try model.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
  }
}

// MARK: - GGUFRowEmbedding

final class GGUFRowEmbedding: Embedding {
  static let defaultBudget = 4_194_304
  private let cache: GGUFRowCache
  let signs: MLXArray?

  override var shape: (Int, Int) { cache.shape }

  init(_ tensor: GGUFArchive.Tensor, signs: MLXArray?) {
    cache = GGUFRowCache(tensor)
    self.signs = signs
    super.init(weight: cache.makeBuffer())
    freeze()
  }

  // Check the entire prompt before prefill changes any recurrent or attention state.
  static func validatePrompt(_ tokens: MLXArray, model: any LLMModel, prefill: PrefillParameters)
    throws
  {
    let embedding =
      (model as? Qwen4MoEModel)?.model.embedding
      ?? (model as? any InputOnlyEmbeddingsProviding)?.inputOnlyEmbeddings.first
    guard let table = embedding as? GGUFRowEmbedding else { return }
    if prefill.checksCancellation { try Task.checkCancellation() }
    _ = try table.cache.indices(tokens)
  }

  override func callAsFunction(_ x: MLXArray) -> MLXArray {
    // Embedding requires a nonthrowing lookup after the prompt passes validation.
    let result = Result {
      try cache.rows(x, in: weight) { decoded in
        guard let signs else { return decoded }
        return SignedBlockHadamard(blockSize: GGUFHadamard.block)
          .inverse(decoded, signs: signs, useKernel: !training)
      }
    }
    let rows: MLXArray?
    let message: String
    switch result {
    case .success(let output):
      rows = output
      message = ""
    case .failure(let error):
      rows = nil
      message = "Cannot read GGUF embedding rows. \(error)"
    }
    precondition(rows != nil, message)
    return rows.unsafelyUnwrapped
  }

  override func asLinear(_ x: MLXArray) -> MLXArray {
    precondition(
      weight.dim(0) == shape.0, "A tied output projection requires the entire embedding table.")
    return super.asLinear(x)
  }
}
