//
//  EmbeddingResponse.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "EmbeddingResponse")

extension EmbeddingServerResult {
  public func responseData(modelID: String, request: OpenAIEmbeddingRequest) throws -> Data {
    guard output.count == request.items.count else { throw Self.invalidOutput() }
    let rows = try values(dimensions: request.dimensions).enumerated().map { index, values in
      EmbeddingRow(
        index: index,
        values: values,
        format: request.format)
    }
    let result = EmbeddingResponse(
      data: rows,
      model: modelID,
      usage: .init(promptTokens: promptTokens, totalTokens: promptTokens))
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    return try encoder.encode(result)
  }

  private func values(dimensions: Int?) throws -> [EmbeddingRow.Values] {
    switch output {
    case .vectors(let vectors):
      guard let width = vectors.first?.count, width > 0,
        vectors.allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) })
      else { throw Self.invalidOutput() }
      return vectors.map { .vector(Self.reduced($0, dimensions: dimensions)) }
    case .matrices(let matrices):
      guard let width = matrices.first?.first?.count, width > 0 else {
        throw Self.invalidOutput()
      }
      return try matrices.map { matrix in
        guard !matrix.isEmpty, matrix.allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) })
        else { throw Self.invalidOutput() }
        return .matrix(matrix.map { Self.reduced($0, dimensions: dimensions) })
      }
    }
  }

  private static func invalidOutput() -> ModelServerEmbeddingError {
    log.error("embedding.invalid_output")
    return .hostFailed(message: "Invalid embedding output.")
  }

  private static func reduced(_ vector: [Float], dimensions: Int?) -> [Float] {
    guard let dimensions, dimensions < vector.count else { return vector }
    let prefix = vector.prefix(dimensions)
    let norm = prefix.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
    guard norm > 0 else { return Array(prefix) }
    return prefix.map { Float(Double($0) / norm) }
  }
}

// MARK: - EmbeddingResponse

private struct EmbeddingResponse: Encodable {
  struct Usage: Encodable {
    let promptTokens: Int
    let totalTokens: Int
  }

  let object = "list"
  let data: [EmbeddingRow]
  let model: String
  let usage: Usage
}

// MARK: - EmbeddingRow

private struct EmbeddingRow: Encodable {
  enum Values {
    case vector([Float])
    case matrix([[Float]])
  }

  let index: Int
  let values: Values
  let format: OpenAIEmbeddingRequest.Format

  private enum Key: String, CodingKey {
    case embedding
    case index
    case object
    case shape
  }

  func encode(to encoder: Encoder) throws {
    var fields = encoder.container(keyedBy: Key.self)
    try fields.encode(index, forKey: .index)
    try fields.encode("embedding", forKey: .object)
    switch (values, format) {
    case (.vector(let vector), .float):
      try fields.encode(vector, forKey: .embedding)
    case (.vector(let vector), .base64):
      let bytes = vector.map(\.bitPattern.littleEndian).withUnsafeBytes { Data($0) }
      try fields.encode(bytes.base64EncodedString(), forKey: .embedding)
    case (.matrix(let matrix), .float):
      try fields.encode(matrix, forKey: .embedding)
    case (.matrix(let matrix), .base64):
      let blob = try MatrixBlob.encode([matrix])
      try fields.encode(blob.payload.base64EncodedString(), forKey: .embedding)
      try fields.encode([matrix.count, blob.dims], forKey: .shape)
    }
  }
}
