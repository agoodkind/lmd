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
    var controls: [String: Double] = [:]

    enum CodingKeys: String, CodingKey {
      case model, revision, quantization, width, failures, controls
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
    let batchVectors: [[Double]]
    let promptTokens: [Int]

    enum CodingKeys: String, CodingKey {
      case vectors
      case batchVectors = "batch_vectors"
      case promptTokens = "prompt_tokens"
    }
  }

  private struct Served {
    let rows: [[Double]]
    let promptTokens: Int
  }

  static func verify(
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
    var report = try measure(
      checkpoint, width: width, batched: batched, singles: singles, reference: reference)
    report.controls = try comparisons(
      file: file, reference: reference, served: served)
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

  private static func comparisons(
    file: URL, reference: Reference, served: [[Double]]
  ) throws -> [String: Double] {
    func load(_ suffix: String) throws -> Reference {
      let path = file.deletingPathExtension().appendingPathExtension(suffix + ".json")
      let rows = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: path))
      guard rows.promptTokens == reference.promptTokens else {
        throw InferenceFailure("Token counts differ in \(path.lastPathComponent).")
      }
      return rows
    }

    func difference(_ left: [[Double]], _ right: [[Double]]) throws -> Double {
      guard left.count == right.count, !left.isEmpty else {
        throw InferenceFailure("Embedding controls have inconsistent row counts.")
      }
      var maximum = 0.0
      for (first, second) in zip(left, right) {
        maximum = max(maximum, try InferenceQuality.maximumAbsoluteDifference(first, second))
      }
      return maximum
    }

    let cpu16 = try load("cpu-bfloat16")
    let gpu16 = try load("gpu-bfloat16")
    let gpu32 = try load("gpu-float32")
    return [
      "cpu_fp32_batch_vs_single": try difference(reference.batchVectors, reference.vectors),
      "cpu_bf16_batch_vs_single": try difference(cpu16.batchVectors, cpu16.vectors),
      "gpu_fp32_batch_vs_single": try difference(gpu32.batchVectors, gpu32.vectors),
      "gpu_bf16_batch_vs_single": try difference(gpu16.batchVectors, gpu16.vectors),
      "cpu_bf16_vs_fp32": try difference(cpu16.vectors, reference.vectors),
      "gpu_bf16_vs_fp32": try difference(gpu16.vectors, gpu32.vectors),
      "fp32_cpu_vs_gpu": try difference(reference.vectors, gpu32.vectors),
      "bf16_cpu_vs_gpu": try difference(cpu16.vectors, gpu16.vectors),
      "broker_vs_gpu_bf16": try difference(served, gpu16.batchVectors + gpu16.vectors),
    ]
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
