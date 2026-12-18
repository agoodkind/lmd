//
//  EmbeddingOutput.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

/// The embedding result for a batch, in request order.
public enum EmbeddingOutput: Equatable, Sendable {
  /// One token by dimension matrix per item.
  case matrices([[[Float]]])
  /// One pooled vector per item.
  case vectors([[Float]])

  public var count: Int {
    switch self {
    case .vectors(let items): items.count
    case .matrices(let items): items.count
    }
  }

  public var vectorCount: Int {
    switch self {
    case .vectors(let vectors): vectors.count
    case .matrices(let matrices): matrices.reduce(0) { $0 + $1.count }
    }
  }
}
