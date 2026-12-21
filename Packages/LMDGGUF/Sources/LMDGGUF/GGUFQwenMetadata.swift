//
//  GGUFQwenMetadata.swift
//  LMDGGUF
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct GGUFQwenMetadata: Sendable {
  let metadata: [String: GGUFHeader.Value]
  let arch: String
  let tensorNames: Set<String>
  let float32Embedding: Bool

  public init(metadata: [String: GGUFHeader.Value], tensors: [String: GGUFArchive.Tensor]) throws {
    guard case .text(let arch) = metadata["general.architecture"] else {
      throw GGUFError("Missing GGUF architecture.")
    }
    self.metadata = metadata
    self.arch = arch
    tensorNames = Set(tensors.keys)
    float32Embedding = tensors["token_embd.weight"]?.storage == .f32
  }

  func integer(_ key: String) -> Int? {
    GGUFHeader.integer(key, in: metadata)
  }

  public func number(_ field: String) throws -> Int {
    let key = "\(arch).\(field)"
    guard let value = integer(key), value > 0, value <= Int32.max else {
      throw GGUFError("Missing or invalid \(key).")
    }
    return value
  }

  public func array(_ field: String) throws -> [Int] {
    let key = "\(arch).\(field)"
    guard case .integers(let values) = metadata[key] else {
      throw GGUFError("Expected an integer array for \(key).")
    }
    return values
  }

  func real(_ field: String) throws -> Float {
    let key = "\(arch).\(field)"
    guard case .float(let value) = metadata[key], value.isFinite, value > 0 else {
      throw GGUFError("Invalid \(key).")
    }
    return value
  }
}
