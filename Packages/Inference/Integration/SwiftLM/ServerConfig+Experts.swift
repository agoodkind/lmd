//
//  ServerConfig+Experts.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "ServerConfigExperts")

extension ServerConfig {
  func healthPartition(_ plan: PartitionPlan) -> [String: JSONValue] {
    var info = plan.healthInfo
    if experts != nil { info.merge(plan.streamingInfo) { _, value in value } }
    info.removeValue(forKey: "system_ram_gb")
    info["ssd_stream"] = experts != nil
    return info.mapValues(JSONValue.from)
  }

  func appendStorageMetrics(to lines: inout [String]) {
    if let activeDisk { lines.append(contentsOf: activeDisk.prometheus) }
    guard let experts else { return }
    let reads = experts.metrics()
    lines += [
      "# HELP swiftlm_ssd_bytes_read_total Expert weight bytes read from checkpoint files",
      "# TYPE swiftlm_ssd_bytes_read_total counter",
      "swiftlm_ssd_bytes_read_total \(reads.bytesRead)",
      "# TYPE swiftlm_ssd_chunks_total counter",
      "swiftlm_ssd_chunks_total \(reads.readCount)",
      "# TYPE swiftlm_expert_cache_hits_total counter",
      "swiftlm_expert_cache_hits_total \(reads.cacheHits)",
      "# TYPE swiftlm_expert_cache_misses_total counter",
      "swiftlm_expert_cache_misses_total \(reads.cacheMisses)",
      "# TYPE swiftlm_expert_resident_bytes gauge",
      "swiftlm_expert_resident_bytes \(reads.residentBytes)",
    ]
  }

  // Indexed models enforce the context limit before generation and manage their own windows.
  var rotatingCapacity: Int? {
    if fullVisionContext || flint || nativeMTPSnapshots { return nil }
    return indexedAttention || sparse != nil || attentionFormat != nil || activeDisk != nil
      ? nil : ctxSize
  }
}

// MARK: - PartitionPlan

extension PartitionPlan {
  var streamingInfo: [String: any Sendable] {
    [
      "strategy": "ssd_streaming",
      "ssd_stream": true,
      "estimated_tok_s": streamingEstimate,
      "gpu_layers": totalLayers,
      "cpu_layers": 0,
    ]
  }

  private var streamingEstimate: Double {
    let tenths = 10.0
    let estimate = max(estimatedTokensPerSec, estimatedTokensPerSec * overcommitRatio)
    return round(estimate * tenths) / tenths
  }
}
