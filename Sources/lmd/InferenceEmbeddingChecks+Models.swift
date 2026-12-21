//
//  InferenceEmbeddingChecks+Models.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceEmbeddingModels")

extension InferenceEmbeddingChecks {
  struct VisionShape {
    let count: Int
    let width: Int

    init(_ expected: JSONValue, name: String) throws {
      let values = try expected.dList(name)
      let dimensions = 2
      guard values.count == dimensions, case .int(let count) = values[0],
        case .int(let width) = values[1], count > 0, width > 0
      else { throw InferenceFailure("Invalid \(name) reference dimensions.") }
      self.count = count
      self.width = width
    }
  }
}

// MARK: - InferenceEmbeddingChecks.Checks

extension InferenceEmbeddingChecks.Checks {
  func colqwen() async throws {
    let width = Self.compactWidth
    var matrices = [[[Double]]]()
    for name in ["text-embedding", "image-embedding"] {
      let rows = try await embed(.colqwen, name).dList("data")
      guard rows.count == 1, let row = rows.first, try row.dInt("index") == 0 else {
        throw InferenceFailure("Missing ColQwen matrix for \(name).")
      }
      let matrix = try row.dList("embedding").map(vector)
      try context.require(
        !matrix.isEmpty && matrix.allSatisfy { $0.count == width }, "Invalid ColQwen dimensions.")
      matrices.append(matrix)
    }
    let mixed = try await embed(.colqwen, "mixed-embedding").dList("data")
    try context.require(mixed.count == matrices.count, "Expected two ColQwen matrices.")
    for (index, row) in mixed.enumerated() {
      let matrix = matrices[index]
      let shape: JSONValue = .array([.int(matrix.count), .int(width)])
      try context.require(
        try row.dInt("index") == index && row.dField("shape") == shape, "Wrong ColQwen shape.")
      let actual = try unpack(row, width: width * matrix.count)
      try compare(actual, Array(matrix.joined()), "ColQwen \(index)")
    }
    var request = try input(.colqwen, "text-rerank").dMap()
    try await rank(.object(request), "colqwen-text")
    var documents = try JSONValue.object(request).dList("documents")
    guard documents.count > 1,
      let image = try input(.colqwen, "image-embedding").dList("items").first
    else {
      throw InferenceFailure("Incomplete ColQwen ranking fixture.")
    }
    documents[1] = image
    request["documents"] = .array(documents)
    try await rank(.object(request), "colqwen-mixed")
  }

  private func rank(_ request: JSONValue, _ label: String) async throws {
    let reply = try await context.request("/v1/rerank", label: label, body: request)
    let results = try reply.dList("results")
    let documents = try request.dList("documents")
    let indices = try results.map { try $0.dInt("index") }
    try context.require(indices.sorted() == Array(documents.indices), "Invalid ranking indices.")
    var previous = Double.infinity
    for (row, index) in zip(results, indices) {
      let score = try number(row.dField("relevance_score"))
      try context.require(score <= previous, "Scores are out of order.")
      previous = score
      var expected = documents[index]
      if case .string = expected { expected = .object(["text": expected]) }
      try context.require(try row.dField("document") == expected, "Incorrect ranked document.")
    }
    log.debug("inference.ranking_verified label=\(label, privacy: .public)")
  }

  func gemma() async throws {
    let width = 12
    let count = 4
    let image = try await pooled(embed(.gemma, "image-embedding"), count: 1, width: width)
    let audio = try await pooled(embed(.gemma, "audio-embedding"), count: 1, width: width)
    let reply = try await embed(.gemma, "mixed-embedding")
    let mixed = try pooled(reply, count: count, width: width, encoded: true)
    _ = try await pooled(embed(.gemma, "reduced-embedding"), count: 1, width: Self.compactWidth)
    let audioIndex = 2
    try compare(mixed[1], image[0], "Gemma image")
    try compare(mixed[audioIndex], audio[0], "Gemma audio")
  }

  func qwenVision() async throws {
    let expected = try read(.qwen, "expected")
    var cases = [[[Double]]]()
    for name in ["text", "image", "mixed"] {
      let shape = try InferenceEmbeddingChecks.VisionShape(expected, name: name)
      let response = try await embed(.qwen, name)
      let rows = try pooled(response, count: shape.count, width: shape.width)
      cases.append(rows)
      if name == "mixed" {
        let tokens = try response.dField("usage").dInt("prompt_tokens")
        try context.require(
          try tokens == expected.dInt("mixed_prompt_tokens"), "Wrong mixed Qwen usage.")
      }
    }
    let mixed = 2
    guard cases[mixed].count > mixed else { throw InferenceFailure("Missing mixed Qwen image.") }
    try compare(cases[mixed][0], cases[0][0], "Qwen3-VL text")
    try compare(cases[mixed][mixed], cases[1][0], "Qwen3-VL image")
  }

  func lfm() async throws {
    let repeatCount = 128
    let long = String(repeating: "red ", count: repeatCount)
    let request: JSONValue = .object([
      "model": .string(InferenceEmbeddingChecks.Model.lfm.id),
      "input": .array([.string("red"), .string(long)]),
    ])
    let invalid = 400
    let reply = try await context.request(
      "/v1/embeddings", label: "lfm-context", body: request, status: invalid)
    let error = try reply.dField("error")
    guard try error.dString("code") == "context_length_exceeded",
      try error.dString("message").contains("index 1")
    else { throw InferenceFailure("LFM2 did not identify the over-length item.") }
    let reduced = 4
    try await referenceBatch(.lfm, "batch-embedding", width: Self.fullWidth)
    try await referenceBatch(.lfm, "reduced-embedding", width: reduced)
  }

  private func checkUsage(_ reply: JSONValue, tokens: Int) throws {
    let usage = try reply.dField("usage")
    guard try usage.dInt("prompt_tokens") == tokens, try usage.dInt("total_tokens") == tokens
    else { throw InferenceFailure("SigLIP expected \(tokens) tokens.") }
  }

  func siglip() async throws {
    let textTokens = 2
    let imageTokens = 4
    let batch = 2
    var vectors = [[[Double]]]()
    for (name, tokens) in [
      ("text", textTokens), ("image", imageTokens), ("batch", textTokens + imageTokens),
    ] {
      let reply = try await embed(.siglip, "\(name)-embedding")
      try checkUsage(reply, tokens: tokens)
      let encoded = name == "batch"
      vectors.append(
        try pooled(reply, count: encoded ? batch : 1, width: Self.compactWidth, encoded: encoded))
    }
    try compare(vectors[batch][0], vectors[0][0], "SigLIP2 text")
    try compare(vectors[batch][1], vectors[1][0], "SigLIP2 image")
  }

  func fixedSiglip() async throws {
    let expected = try read(.fixed, "embedding-expected")
    for (name, key) in [("image", "single"), ("batch", "batch")] {
      let reply = try await embed(.fixed, "\(name)-embedding")
      try checkUsage(reply, tokens: expected.dInt("\(key)PromptTokens"))
      let reference = try expected.dList("\(key)Vectors").map(vector)
      let rows = try pooled(reply, count: reference.count, width: expected.dInt("dimensions"))
      for (actual, baseline) in zip(rows, reference) {
        try compare(actual, baseline, "Fixed SigLIP", reference: true)
      }
    }
    let failure = try await embed(.fixed, "text-rejected", status: expected.dInt("textStatus"))
    let type = try failure.dField("error").dString("type")
    try context.require(
      try type == expected.dString("textErrorType"), "Wrong SigLIP rejection type.")
  }
}
