//
//  LMDBenchRunCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-10.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import Foundation
import SwiftLMRuntime

// MARK: - LMDBenchRunCommand

struct LMDBenchRunCommand: AsyncParsableCommand {
  private static let defaultBrokerPort: UInt16 = 5_400
  static let configuration = CommandConfiguration(
    commandName: "run",
    abstract: "Run a BenchConfig JSON or TOML file against a local server.",
    discussion: """
      Set ignore_eos to true in a variant to continue past end-of-sequence tokens.
      Use max_tokens to set the requested output length. The report shows the
      completion token count that the server returned.
      """
  )

  @Argument(help: "Path to the BenchConfig JSON or TOML file.")
  var configPath: String

  @Option(help: "Use a running omlx or splash server instead of the LMD broker.")
  var engine: String?

  @Option(help: "Specify the local server port. Only LMD defaults to 5400.")
  var port: UInt16?

  @Flag(help: "Sample host power, temperature, memory and disk activity with macmon during trials.")
  var measureDevice = false

  mutating func run() async throws {
    let reference = try engine.map { name in
      guard let selected = BrokerBenchBackend.ReferenceEngine(rawValue: name) else {
        throw ValidationError("Choose omlx or splash for --engine.")
      }
      guard port != nil else { throw ValidationError("Specify --port for \(name).") }
      return selected
    }
    let localPort = port ?? Self.defaultBrokerPort
    guard localPort > 0 else { throw ValidationError("Choose a nonzero server port.") }
    try await runBenchFromConfig(
      configPath: configPath,
      port: localPort,
      reference: reference,
      measureDevice: measureDevice)
  }

  static func summary(cell: BenchCell, metrics: BenchChatMetrics, bytes: Int) -> String {
    let elapsed = String(format: "%.3fs", metrics.elapsedSeconds)
    let first = metrics.firstTokenSeconds.map { String(format: "%.3fs", $0) } ?? "unavailable"
    let rate = metrics.generationTokensPerSecond.map { String(format: "%.2f", $0) } ?? "unavailable"
    let cached = metrics.cachedTokens.map(String.init) ?? "unavailable"
    let policy = metrics.requestedIgnoreEos.map { " requested_ignore_eos=\($0 == .ignore)" } ?? ""
    var draft = ""
    if let speculation = metrics.dflash {
      let fraction = speculation.acceptanceRate.map { String(format: "%.4f", $0) } ?? "unavailable"
      draft =
        " draft_accepted=\(speculation.acceptedTokens) draft_proposed=\(speculation.proposedTokens)"
        + " acceptance_rate=\(fraction) verify_cycles=\(speculation.verifyCycles)"
        + " verify_ms=\(speculation.verifyMs) dflash_elapsed_ms=\(speculation.elapsedMs)"
      if let duration = speculation.draftMs { draft += " draft_ms=\(duration)" }
      if let duration = speculation.replayMs { draft += " replay_ms=\(duration)" }
    }
    return " ✓ \(elapsed) \(bytes)B [\(cell.variant.name)] first_token=\(first) "
      + "generation_tokens_per_second=\(rate) prompt_tokens=\(metrics.promptTokens) "
      + "cached_tokens=\(cached) completion_tokens=\(metrics.completionTokens)" + policy + draft
  }
}
