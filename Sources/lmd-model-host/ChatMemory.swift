//
//  ChatMemory.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMHostProtocol

private let log = AppLogger.logger(category: "ChatMemory")
private let signposter = AppLogger.signposter()

enum ChatMemory {
  private struct Reading: Decodable {
    let activeBytes: Int64
    let cacheBytes: Int64
    let peakBytes: Int64
    let loadPeakBytes: Int64
    let limitBytes: Int64
    let reasoning: BackendReasoning?
  }

  static func sample(
    port: Int,
    processID: pid_t,
    read: (URLRequest) async throws -> (Data, URLResponse) = { request in
      try await URLSession.shared.data(for: request)
    }
  ) async throws -> BackendStats {
    let span = signposter.beginInterval("chat.memory", id: signposter.makeSignpostID())
    defer { signposter.endInterval("chat.memory", span) }
    guard let url = URL(string: "http://localhost:\(port)/swiftlmd/memory") else {
      throw URLError(.badURL)
    }
    let request = URLRequest(
      url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 1)
    let (data, response) = try await read(request)
    let ok = 200
    guard (response as? HTTPURLResponse)?.statusCode == ok else {
      throw URLError(.badServerResponse)
    }
    let stats = try JSONDecoder().decode(Reading.self, from: data)
    guard stats.activeBytes >= 0, stats.cacheBytes >= 0, stats.loadPeakBytes >= 0,
      stats.peakBytes >= max(stats.activeBytes, stats.loadPeakBytes), stats.limitBytes >= 0
    else { throw URLError(.cannotParseResponse) }
    let rss = try HostMemory.childProcessRSS(processID: processID)
    log.debug("chat.memory_sampled active=\(stats.activeBytes, privacy: .public)")
    return BackendStats(
      rssBytes: rss,
      gpuActiveBytes: stats.activeBytes,
      gpuCacheBytes: stats.cacheBytes,
      allocator: .init(
        peakBytes: stats.peakBytes,
        loadPeakBytes: stats.loadPeakBytes,
        limitBytes: stats.limitBytes,
        reasoning: stats.reasoning))
  }
}
