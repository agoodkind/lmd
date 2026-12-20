//
//  RankingRequest.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLLM
import MLXLMCommon

struct RankingRequest: Decodable {
  let model: String?
  let query: String
  let documents: [String]
  let instruction: String?
  let topN: Int?
  let returnDocuments: Bool

  enum CodingKeys: String, CodingKey {
    case model, query, documents, instruction
    case topN = "top_n"
    case returnDocuments = "return_documents"
  }

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    model = try fields.decodeIfPresent(String.self, forKey: .model)
    query = try fields.decode(String.self, forKey: .query)
    documents = try fields.decode([String].self, forKey: .documents)
    instruction = try fields.decodeIfPresent(String.self, forKey: .instruction)
    topN = try fields.decodeIfPresent(Int.self, forKey: .topN)
    returnDocuments = try fields.decodeIfPresent(Bool.self, forKey: .returnDocuments) ?? false
  }

  struct RankedDocument: Encodable {
    let index: Int
    let relevanceScore: Double
    let document: [String: String]?

    enum CodingKeys: String, CodingKey {
      case index, document
      case relevanceScore = "relevance_score"
    }
  }

  struct Output: Encodable {
    let model: String
    let results: [RankedDocument]
  }

  func scoreEncoder(_ reranker: RerankerContainer, prefillSize: Int, limit: Int?) async throws
    -> Data
  {
    guard instruction == nil else {
      throw ScoringError("instruction", "Encoder rerankers do not accept instructions.")
    }
    return try await score(using: reranker, prefillSize: prefillSize, encoderLimit: limit)
  }

  func score(using reranker: any Reranker, prefillSize: Int, encoderLimit: Int? = nil) async throws
    -> Data
  {
    guard !documents.isEmpty else { throw ScoringError("documents", "Provide documents to rank.") }
    if let topN, topN <= 0 { throw ScoringError("top_n", "Provide a positive top_n.") }
    var options = RerankExecutionOptions(prefillStepSize: prefillSize, truncation: .error)
    if let encoderLimit { options.maxBatchTokens = min(options.maxBatchTokens, encoderLimit) }
    let response = try await reranker.rerank(
      query: query,
      documents: documents,
      instruction: instruction,
      topK: topN,
      options: options)
    let results = response.results.map { result in
      RankedDocument(
        index: result.index,
        relevanceScore: result.score,
        document: returnDocuments ? ["text": documents[result.index]] : nil)
    }
    return try JSONEncoder().encode(Output(model: model ?? response.modelID, results: results))
  }

  static func reranker(container: ModelContainer, modelID: String, limit: Int?) async throws
    -> RerankerContainer
  {
    let jinaLimit = 131_072
    let qwenLimit = 8_192
    let documentLimit = 64
    let jina = await container.perform { context in context.model is JinaRerankerModel }
    if jina {
      let score: RerankerContainer.ScoreOperation = { query, documents, instruction, options in
        try await container.listwiseRerankerScores(
          query: query,
          documents: documents,
          instruction: instruction,
          maxInputTokens: min(limit ?? jinaLimit, jinaLimit),
          maximumDocuments: documentLimit,
          options: options)
      }
      return RerankerContainer(
        modelID: modelID, scoreKind: .cosineSimilarity, scoreOperation: score)
    }
    let qwen = await container.perform { context in context.model is Qwen3Model }
    guard qwen, modelID.localizedCaseInsensitiveContains("rerank") else {
      throw ScoringError("model", "Choose a JinaForRanking or Qwen3 reranker checkpoint.")
    }
    let score: RerankerContainer.ScoreOperation = { query, documents, instruction, options in
      try await container.causalRerankerScores(
        query: query,
        documents: documents,
        instruction: instruction,
        maxInputTokens: min(limit ?? qwenLimit, qwenLimit),
        options: options)
    }
    return RerankerContainer(
      modelID: modelID,
      scoreKind: .normalizedRelevance,
      scoreOperation: score)
  }
}
