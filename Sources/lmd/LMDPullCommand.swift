//
//  LMDPullCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-10.
//  Copyright © 2026, all rights reserved.
//

import ArgumentParser
import SwiftLMRuntime

// MARK: - LMDPullCommand

struct LMDPullCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "pull",
    abstract: "Download a model from Hugging Face.",
    aliases: ["download"]
  )

  @Argument(help: "Hugging Face slug in `<namespace>/<name>` format.")
  var slug: String

  @Option(help: "Select mlx or gguf when the repository offers both.")
  var format: String?

  @Option(help: "Select a GGUF file by repository path. The download includes all its shards.")
  var file: String?

  @Option(help: "Choose a GGUF vision projector by repository path from the model's directory.")
  var projector: String?

  @Option(help: "Also download an MLX draft model from this namespace/name repository.")
  var draft: String?

  func run() throws {
    _ = try HubSelection.repository(slug)
    if let draft {
      _ = try HubSelection.repository(draft)
      guard draft != slug else { throw ValidationError("Use a different draft repository.") }
    }
    let selection = HubSelection(format: try hubFormat(format), file: file, projector: projector)
    try selection.validate()
    try pullCommand(slug: slug, selection: selection)
    if let draft { try pullCommand(slug: draft, selection: HubSelection(format: .mlx)) }
  }
}
