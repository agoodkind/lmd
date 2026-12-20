//
//  PromptCacheScope.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation

public struct PromptCacheSalt: Sendable, Decodable {
  public let digest: String

  public init(from decoder: Swift.Decoder) throws {
    let value = try decoder.singleValueContainer()
    let salt = try value.decode(String.self)
    guard !salt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
      throw DecodingError.dataCorruptedError(
        in: value, debugDescription: "cache_salt cannot be empty.")
    }
    digest = Data(SHA256.hash(data: Data(salt.utf8))).base64EncodedString()
  }
}

// MARK: - PromptCacheScope

public struct PromptCacheScope: Sendable {
  public let digest: String?
  public let generation: UInt64

  public init(digest: String?, generation: UInt64) {
    self.digest = digest
    self.generation = generation
  }
}
