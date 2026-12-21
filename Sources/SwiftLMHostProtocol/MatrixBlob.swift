//
//  MatrixBlob.swift
//  SwiftLMHostProtocol
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public enum MatrixBlobError: Error, Equatable {
  case invalidShape
  case payloadTooLarge
}

// MARK: - MatrixBlob

public enum MatrixBlob {
  public static let maximumPayloadBytes = OpenAIEmbeddingRequest.maximumBodyBytes

  public struct Encoded: Sendable {
    public let dims: Int
    public let rows: [Int]
    public let payload: Data
  }

  /// The byte count of a nonempty, rectangular matrix.
  public static func payloadBytes(_ matrix: [[Float]]) throws -> Int {
    guard let width = matrix.first?.count, width > 0,
      matrix.allSatisfy({ $0.count == width && $0.allSatisfy(\.isFinite) })
    else { throw MatrixBlobError.invalidShape }
    return try byteCount(dims: width, rows: [matrix.count])
  }

  public static func encode(_ matrices: [[[Float]]]) throws -> Encoded {
    guard let dims = matrices.first?.first?.count, dims > 0,
      matrices.allSatisfy({ matrix in
        !matrix.isEmpty && matrix.allSatisfy { $0.count == dims && $0.allSatisfy(\.isFinite) }
      })
    else { throw MatrixBlobError.invalidShape }
    let rows = matrices.map(\.count)
    _ = try byteCount(dims: dims, rows: rows)
    return Encoded(
      dims: dims, rows: rows, payload: VectorBlob.encode(matrices.flatMap(\.self)).payload)
  }

  public static func decode(dims: Int, rows: [Int], payload: Data) throws -> [[[Float]]] {
    guard try byteCount(dims: dims, rows: rows) == payload.count else {
      throw MatrixBlobError.invalidShape
    }
    let vectors = try VectorBlob.decode(dims: dims, payload: payload)
    guard vectors.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
      throw MatrixBlobError.invalidShape
    }
    var offset = 0
    return rows.map { count in
      defer { offset += count }
      return Array(vectors[offset..<(offset + count)])
    }
  }

  private static func byteCount(dims: Int, rows: [Int]) throws -> Int {
    guard dims > 0, !rows.isEmpty, rows.allSatisfy({ $0 > 0 }) else {
      throw MatrixBlobError.invalidShape
    }
    let floatBytes = MemoryLayout<Float>.size
    guard dims <= maximumPayloadBytes / floatBytes else { throw MatrixBlobError.payloadTooLarge }
    let rowBytes = dims * floatBytes
    return try rows.reduce(0) { total, count in
      guard count <= (maximumPayloadBytes - total) / rowBytes else {
        throw MatrixBlobError.payloadTooLarge
      }
      return total + count * rowBytes
    }
  }
}
