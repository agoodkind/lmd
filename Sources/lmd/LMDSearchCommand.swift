//
//  LMDSearchCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMControl
import SwiftLMRuntime

private let log = AppLogger.logger(category: "SearchCommand")

struct LMDSearchCommand: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "search",
    abstract: "Search Hugging Face for MLX models and complete GGUF variants."
  )

  @Argument(help: "Search model IDs for this text.")
  var query: String

  @Option(help: "Filter by mlx or gguf.")
  var format: String?

  @Flag(help: "Show repositories with draft, DFlash, EAGLE, speculative or MTP in the ID or tags.")
  var draft = false

  @Option(help: "Limit the number of matching model and format pairs.")
  var limit = 10

  func run() async throws {
    let selected = try hubFormat(format)
    let client = try BrokerClient()
    defer { client.close() }
    let matches: [HubSelection.Match]
    do {
      matches = try await client.searchHub(
        query: query, format: selected, draftsOnly: draft, limit: limit)
    } catch let error as BrokerError {
      throw ValidationError(error.message)
    }
    log.info("search.completed matches=\(matches.count, privacy: .public)")
    for match in matches {
      let kind = match.draft ? "draft" : "model"
      let lines =
        ["\(match.slug)\t\(match.format.rawValue)\t\(kind)"]
        + match.files.map { "  --file \($0)" }
      try FileHandle.standardOutput.write(
        contentsOf: Data((lines.joined(separator: "\n") + "\n").utf8))
    }
  }
}

func hubFormat(_ value: String?) throws -> HubSelection.Format? {
  guard let value else { return nil }
  guard let format = HubSelection.Format(rawValue: value.lowercased()) else {
    throw ValidationError("Use mlx or gguf for --format.")
  }
  return format
}
