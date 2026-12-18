//
//  EmbeddingSlices.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "EmbeddingSlices")

struct EmbeddingSlices {
  private var vectors = [[Float]]()
  private var matrices = [[[Float]]]()
  private var remainingBytes = MatrixBlob.maximumPayloadBytes

  mutating func append(_ output: EmbeddingOutput) throws {
    switch output {
    case .vectors(let items):
      guard matrices.isEmpty else { throw MatrixBlobError.invalidShape }
      vectors.append(contentsOf: items)
    case .matrices(let items):
      guard vectors.isEmpty else { throw MatrixBlobError.invalidShape }
      for matrix in items {
        let bytes = try MatrixBlob.payloadBytes(matrix)
        guard bytes <= remainingBytes else { throw MatrixBlobError.payloadTooLarge }
        remainingBytes -= bytes
      }
      matrices.append(contentsOf: items)
    }
  }

  var result: EmbeddingOutput {
    matrices.isEmpty ? .vectors(vectors) : .matrices(matrices)
  }
}

// MARK: - EmbeddingOutput

extension EmbeddingOutput {
  func frame(requestID: UUID) throws -> BackendFrame {
    switch self {
    case .vectors(let items):
      let blob = VectorBlob.encode(items)
      return .vectors(requestID: requestID, dims: blob.dims, payload: blob.payload)
    case .matrices(let items):
      let blob = try MatrixBlob.encode(items)
      log.debug("embedding.matrix_frame count=\(blob.rows.count, privacy: .public)")
      return .matrices(
        requestID: requestID, dims: blob.dims, rows: blob.rows, payload: blob.payload)
    }
  }
}
