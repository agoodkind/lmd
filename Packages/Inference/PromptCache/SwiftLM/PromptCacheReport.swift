//
//  PromptCacheReport.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import LMDServing

private let log = AppLogger.logger(category: "PromptCacheReport")

struct PromptCacheReport: Encodable, Sendable {
  let enabled: Bool
  let entries: Int
  let maxEntries: Int
  let hits: Int
  let misses: Int
  let diskHits: Int
  let evictions: Int
  let sharedBlocks: Int
  let sharedBytes: Int
  /// Logical tensor sizes exclude allocator overhead, views' backing storage and token IDs.
  let retainedTensorBytes: Int
  /// The portion of retainedTensorBytes that DFlash2 uses for target activations.
  let retainedFeatureBytes: Int
  let retainedReplyBytes: Int
  let retainedCheckpointBytes: Int
  let diskEntries: Int
  let diskBytes: Int64
  let diskLimitBytes: Int64
}

// MARK: - registerPromptCacheRoutes

func registerPromptCacheRoutes(_ router: Router<ConnectionRequestContext>, cache: PromptCache) {
  @Sendable func report(clear: Bool) async throws -> Response {
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    let data = try await encoder.encode(cache.report(clear: clear))
    return Response(
      status: .ok, headers: jsonHeaders(), body: .init(byteBuffer: ByteBuffer(bytes: data)))
  }
  router.get("/swiftlmd/prompt-cache") { _, _ in try await report(clear: false) }
  router.delete("/swiftlmd/prompt-cache") { _, _ in try await report(clear: true) }
}
