//
//  InferenceTrainedEmbeddings.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceTrainedEmbeddings")

enum InferenceTrainedEmbeddings {
  static let suite = "trained-embeddings"
  static let repos = [
    "mlx-community/embeddinggemma-2-bf16",
    "mlx-community/LFM2.5-Embedding-350M-bf16",
    "mlx-community/Qwen3-VL-Embedding-2B-bf16",
  ]
  static let inputs = [
    "query: What causes the northern lights?",
    "document: Charged particles from the Sun strike gases in the upper atmosphere, "
      + "and the gases emit green and red light.",
    "document: A sourdough starter needs flour, water and a feeding every day.",
    "query: How long should bread dough rise before baking?",
  ]
  static let exporterTest = "TrainedEmbeddingReferenceTests"
  static let planVariable = "LMD_TRAINED_EMBEDDING_PLAN"

  static func slug(_ repo: String) -> String {
    repo.replacingOccurrences(of: "/", with: "--")
  }

  static func run(
    context: InferenceContext,
    checkpoints: [InferenceCheckpoint],
    references: URL,
    reserveBytes: Int64
  ) async throws {
    let catalog = try await context.request("/v1/models", label: "trained-catalog").dList("data")
    let checker = InferenceEmbeddingChecks.Checks(context: context)
    var checks = InferenceChecks()
    for checkpoint in checkpoints {
      try await checks.attempt(checkpoint.repo) {
        let admission = try await admit(checkpoint, context: context, reserveBytes: reserveBytes)
        let record = context.evidence.appending(
          component: "admission-\(slug(checkpoint.repo)).json")
        try admission.save(to: record)
        if let limit = admission.blockingLimit {
          throw InferenceFailure(
            "Skipped \(checkpoint.repo) at the \(limit.rawValue) limit. See \(record.path).")
        }
        try discover(checkpoint.repo, in: catalog)
        try await withInferenceModel(checkpoint.repo) {
          try await verify(checkpoint, checker: checker, references: references)
        } unload: {
          _ = try await context.request(
            "/api/v1/models/unload",
            label: "\(slug(checkpoint.repo))-unload",
            body: .object(["model": .string(checkpoint.repo)]))
        }
      }
    }
    try checks.finish(at: context.evidence.appending(component: "trained-embedding-checks.json"))
    log.notice("inference.trained_embeddings_verified")
  }

  static func admit(
    _ checkpoint: InferenceCheckpoint, context: InferenceContext, reserveBytes: Int64
  ) async throws -> InferenceAdmission {
    let present = exists(checkpoint)
    var estimate: Int64?
    if present {
      let body: JSONValue = .object([
        "model": .string(checkpoint.repo), "estimate_only": .bool(true),
      ])
      let reply = try await context.request(
        "/api/v1/models/load", label: "\(slug(checkpoint.repo))-estimate", body: body)
      estimate = Int64(try reply.dInt("reservation_bytes"))
    }
    let memory = InferenceAdmission.MemoryReading(
      availableBytes: try InferenceProcess.availableMemory(),
      pressureLevel: try InferenceProcess.memoryPressure())
    return InferenceAdmission.decide(
      checkpoint: checkpoint,
      pathExists: present,
      estimateBytes: estimate,
      memory: memory,
      reserveBytes: reserveBytes)
  }

  private static func discover(_ repo: String, in catalog: [JSONValue]) throws {
    guard let row = try catalog.first(where: { try $0.dString("id") == repo }),
      try row.dString("kind") == "embedding"
    else { throw InferenceFailure("The broker catalog does not list \(repo) as an embedding.") }
  }

  struct Report: Encodable {
    let model: String
    let revision: String
    let quantization: String
    let width: Int
    let maximumNormError: Double
    let normalizationTolerance: Double
    let batchSingleMaximumDifference: Double
    let batchTolerance: Double
    let referenceMaximumDifference: Double
    let referenceTolerance: Double
    let minimumReferenceCosine: Double
    let promptTokens: [Int]
    let referencePromptTokens: [Int]
    let failures: [String]

    enum CodingKeys: String, CodingKey {
      case model, revision, quantization, width, failures
      case maximumNormError = "maximum_norm_error"
      case normalizationTolerance = "normalization_tolerance"
      case batchSingleMaximumDifference = "batch_single_maximum_difference"
      case batchTolerance = "batch_tolerance"
      case referenceMaximumDifference = "reference_maximum_difference"
      case referenceTolerance = "reference_tolerance"
      case minimumReferenceCosine = "minimum_reference_cosine"
      case promptTokens = "prompt_tokens"
      case referencePromptTokens = "reference_prompt_tokens"
    }
  }

  private struct Reference: Decodable {
    let vectors: [[Double]]
    let promptTokens: [Int]

    enum CodingKeys: String, CodingKey {
      case vectors
      case promptTokens = "prompt_tokens"
    }
  }

  private struct Served {
    let rows: [[Double]]
    let promptTokens: Int
  }

  private static func verify(
    _ checkpoint: InferenceCheckpoint,
    checker: InferenceEmbeddingChecks.Checks,
    references: URL
  ) async throws {
    let width = try expectedWidth(checkpoint.location)
    let file = referenceFile(checkpoint.repo, in: references)
    let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: file))
    guard reference.vectors.count == inputs.count, reference.promptTokens.count == inputs.count
    else { throw InferenceFailure("The \(checkpoint.repo) reference has the wrong row count.") }
    let label = slug(checkpoint.repo)
    let batched = try await embed(
      inputs, checkpoint.repo, label: "\(label)-batch", checker: checker)
    var singles: [Served] = []
    for (index, input) in inputs.enumerated() {
      singles.append(
        try await embed(
          [input], checkpoint.repo, label: "\(label)-single-\(index)", checker: checker))
    }
    let served = batched.rows + singles.flatMap(\.rows)
    let widths = Set((served + reference.vectors).map(\.count))
    guard widths == [width] else {
      throw InferenceFailure(
        "Row widths \(widths.sorted()) differ from the configured width \(width) for \(checkpoint.repo)."
      )
    }
    let report = try measure(
      checkpoint, width: width, batched: batched, singles: singles, reference: reference)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let destination = checker.context.evidence.appending(component: "trained-\(label).json")
    try encoder.encode(report).write(to: destination, options: .atomic)
    log.notice(
      "trained.embedding_measured model=\(checkpoint.repo, privacy: .public) reference_difference=\(report.referenceMaximumDifference, privacy: .public)"
    )
    guard report.failures.isEmpty else {
      throw InferenceFailure(report.failures.joined(separator: " "))
    }
  }

  private static func embed(
    _ texts: [String], _ repo: String, label: String, checker: InferenceEmbeddingChecks.Checks
  ) async throws -> Served {
    let body: JSONValue = .object([
      "model": .string(repo), "input": .array(texts.map(JSONValue.string)),
    ])
    let reply = try await checker.context.request("/v1/embeddings", label: label, body: body)
    let rows = try reply.dList("data")
    try checker.context.require(
      rows.count == texts.count, "Expected \(texts.count) rows for \(label).")
    var vectors: [[Double]] = []
    for (index, row) in rows.enumerated() {
      try checker.context.require(try row.dInt("index") == index, "Wrong row index in \(label).")
      vectors.append(try checker.vector(row.dField("embedding")))
    }
    return Served(rows: vectors, promptTokens: try reply.dField("usage").dInt("prompt_tokens"))
  }

  private static func measure(
    _ checkpoint: InferenceCheckpoint,
    width: Int,
    batched: Served,
    singles: [Served],
    reference: Reference
  ) throws -> Report {
    typealias Limits = InferenceEmbeddingChecks.Checks
    let singleRows = singles.flatMap(\.rows)
    let tokens = singles.map(\.promptTokens)
    let normError = (batched.rows + singleRows).reduce(0.0) { worst, row in
      max(worst, abs(row.reduce(0.0) { $0 + $1 * $1 }.squareRoot() - 1))
    }
    var batchDifference = 0.0
    var referenceDifference = 0.0
    var minimumCosine = 1.0
    for (index, expected) in reference.vectors.enumerated() {
      let row = batched.rows[index]
      let single = singleRows[index]
      batchDifference = max(
        batchDifference, try InferenceQuality.maximumAbsoluteDifference(row, single))
      for actual in [row, single] {
        referenceDifference = max(
          referenceDifference, try InferenceQuality.maximumAbsoluteDifference(actual, expected))
        minimumCosine = min(minimumCosine, try InferenceQuality.cosineSimilarity(actual, expected))
      }
    }
    var failures: [String] = []
    if normError >= Limits.normalizationTolerance {
      failures.append("Norm error \(normError) is not below \(Limits.normalizationTolerance).")
    }
    if batchDifference >= Limits.tolerance {
      failures.append("Batched rows differ from single rows by \(batchDifference).")
    }
    if referenceDifference >= Limits.referenceTolerance {
      failures.append("BF16 rows differ from the FP32 reference by \(referenceDifference).")
    }
    if tokens != reference.promptTokens || batched.promptTokens != tokens.reduce(0, +) {
      failures.append("Prompt token counts differ from the reference.")
    }
    return Report(
      model: checkpoint.repo,
      revision: checkpoint.revision,
      quantization: checkpoint.quantization,
      width: width,
      maximumNormError: normError,
      normalizationTolerance: Limits.normalizationTolerance,
      batchSingleMaximumDifference: batchDifference,
      batchTolerance: Limits.tolerance,
      referenceMaximumDifference: referenceDifference,
      referenceTolerance: Limits.referenceTolerance,
      minimumReferenceCosine: minimumCosine,
      promptTokens: tokens,
      referencePromptTokens: reference.promptTokens,
      failures: failures)
  }
}
