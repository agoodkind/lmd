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
  func healthDetails(plan: PartitionPlan?) throws -> String {
    var details = ""
    if let plan {
      var info = plan.healthInfo
      if experts != nil {
        info["strategy"] = "ssd_streaming"
        info["estimated_tok_s"] = plan.streamingEstimate
        info["gpu_layers"] = plan.totalLayers
        info["cpu_layers"] = 0
      }
      info.removeValue(forKey: "system_ram_gb")
      info["ssd_stream"] = experts != nil
      let data = try JSONSerialization.data(withJSONObject: info)
      details += ",\"partition\":" + (try jsonText(data))
    }
    if let experts {
      let encoder = JSONEncoder()
      encoder.keyEncodingStrategy = .convertToSnakeCase
      let data = try encoder.encode(experts.metrics())
      details += ",\"experts\":" + (try jsonText(data))
    }
    return details
  }

  private func jsonText(_ data: Data) throws -> String {
    guard let text = String(data: data, encoding: .utf8) else {
      throw EncodingError.invalidValue(
        data,
        .init(codingPath: [], debugDescription: "The health response requires UTF-8 JSON.")
      )
    }
    return text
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
  var streamingEstimate: Double {
    let tenths = 10.0
    let estimate = max(estimatedTokensPerSec, estimatedTokensPerSec * overcommitRatio)
    return round(estimate * tenths) / tenths
  }
}
