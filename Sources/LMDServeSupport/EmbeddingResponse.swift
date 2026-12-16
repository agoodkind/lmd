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
    guard vectors.count == request.items.count, let width = vectors.first?.count, width > 0,
      vectors.allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) })
    else {
      log.error("embedding.invalid_vectors")
      throw ModelServerEmbeddingError.hostFailed(message: "Invalid embedding output.")
    }
    let rows = vectors.enumerated().map { index, vector in
      EmbeddingRow(
        index: index,
        values: Self.reduced(vector, dimensions: request.dimensions),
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
  let index: Int
  let values: [Float]
  let format: OpenAIEmbeddingRequest.Format

  private enum Key: String, CodingKey {
    case embedding
    case index
    case object
  }

  func encode(to encoder: Encoder) throws {
    var fields = encoder.container(keyedBy: Key.self)
    try fields.encode(index, forKey: .index)
    try fields.encode("embedding", forKey: .object)
    switch format {
    case .float:
      try fields.encode(values, forKey: .embedding)
    case .base64:
      let bytes = values.map(\.bitPattern.littleEndian).withUnsafeBytes { Data($0) }
      try fields.encode(bytes.base64EncodedString(), forKey: .embedding)
    }
  }
}
