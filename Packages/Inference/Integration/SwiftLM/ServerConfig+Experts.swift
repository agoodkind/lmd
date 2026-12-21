//
//  ServerConfig+Experts.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ServerConfigExperts")

extension ServerConfig {
  func expertHealthData() throws -> Data? {
    guard let experts else { return nil }
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    return try encoder.encode(experts.metrics())
  }

  // Indexed models enforce the context limit before generation and manage their own windows.
  var rotatingCapacity: Int? {
    if fullVisionContext || flint || nativeMTPSnapshots { return nil }
    return indexedAttention || sparse != nil || attentionFormat != nil || activeDisk != nil
      ? nil : ctxSize
  }

}
