//
//  LMDClusterCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterCommand")

struct LMDClusterCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "cluster",
    abstract: "Plan model placement and run Llama, Qwen2 or dense Qwen3 inference across Macs.",
    subcommands: [
      ClusterDiscovery.Advertise.self, ClusterDiscovery.Peers.self, ClusterInventory.self,
      Plan.self, ClusterInfer.self, ClusterGenerate.self, ClusterWorker.self, ClusterRing.self,
    ]
  )

  struct Plan: ParsableCommand {
    static let configuration = CommandConfiguration(
      commandName: "plan",
      abstract: "Print a JSON layer assignment without loading a model or contacting peers.",
      discussion: """
        Each peer gets at least one consecutive layer in input order. The planner minimizes
        the largest fraction of a peer's budget in use, including fixed overhead.
        Layer numbers start at zero. Each range excludes endLayerExclusive.

        Example input
        {
          "peers": [{"id": "mini", "availableBytes": 8}, {"id": "studio", "availableBytes": 16}],
          "layerBytes": [3, 4, 6, 2],
          "firstOverheadBytes": 1,
          "lastOverheadBytes": 2
        }
        """
    )

    @Argument(
      help: "Read peer budgets, layer sizes and fixed overhead in bytes from this JSON file.")
    var input: String

    func run() throws {
      let signposter = AppLogger.signposter()
      let interval = signposter.beginInterval("ClusterPlan", id: signposter.makeSignpostID())
      defer { signposter.endInterval("ClusterPlan", interval) }

      let data = try Data(contentsOf: URL(fileURLWithPath: input))
      let request: LayerPartitionRequest
      do {
        request = try JSONDecoder().decode(LayerPartitionRequest.self, from: data)
      } catch let error as DecodingError {
        throw ValidationError("Cannot decode \(input). \(Self.message(for: error))")
      }

      let encoder = JSONEncoder()
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
      var output = try encoder.encode(request.plan())
      output.append(contentsOf: "\n".utf8)
      try FileHandle.standardOutput.write(contentsOf: output)
      log.notice("cluster.plan_written")
    }

    private static func message(for error: DecodingError) -> String {
      switch error {
      case .keyNotFound(let key, _):
        return "Provide the required field \(key.stringValue)."
      case .typeMismatch(_, let context), .valueNotFound(_, let context),
        .dataCorrupted(let context):
        let path = context.codingPath.map(\.stringValue).joined(separator: ".")
        guard !path.isEmpty else { return context.debugDescription }
        return "Check \(path). \(context.debugDescription)"
      @unknown default:
        return error.localizedDescription
      }
    }
  }
}
