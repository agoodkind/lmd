//
//  LMDProfileCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ProfileCommand")

struct LMDProfileCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "profile",
    abstract: "Manage request defaults for local chat models.",
    subcommands: [Save.self, List.self, Show.self, Delete.self]
  )

  struct Save: ParsableCommand {
    static let configuration = CommandConfiguration(
      abstract: "Create or replace a profile. Use <model>:<name> as the request model.",
      discussion: """
        Explicit request fields override profile defaults in the JSON file.
        Set temperature from 0 through 2. Positive values below 0.01 use 0.01.
        Set top_p above 0 and at most 1. Set min_p from 0 through 1.
        Use -1, zero or a positive integer for top_k.

        Set presence_penalty and frequency_penalty from -2 through 2.
        Use a positive repetition_penalty and an integer seed.
        Set stop to a string or an array of up to four strings. Each string
        must contain 1 through 16,384 characters. Choose max_tokens or
        max_completion_tokens to limit the output length.

        Set ignore_eos to true to continue generation past an end-of-sequence
        token. A request can restore normal stopping with ignore_eos set to false.

        Set reasoning_effort or enable_thinking at the top level or in
        chat_template_kwargs. Choose none, off, on, minimal, low, medium,
        high, xhigh or max for reasoning_effort. Set a separate token cap
        with thinking_budget or thinking_token_budget. An explicit request
        that disables thinking also suppresses the profile's token cap.

        Example
        {"temperature": 0.2, "max_tokens": 256, "chat_template_kwargs": {"reasoning_effort": "low"}}
        """
    )

    @Argument(help: "Choose a chat model from lmd ls.")
    var model: String

    @Argument(help: "Use letters, numbers, dots, underscores or dashes.")
    var name: String

    @Argument(help: "Read the JSON defaults from this file.")
    var file: String

    func run() throws {
      let catalog = ModelCatalog.Index(catalog: ModelCatalog(roots: ModelCatalog.defaultRoots))
      let defaults = try Data(contentsOf: URL(fileURLWithPath: file))
      let profile = try ModelProfileStore().save(
        modelID: model, name: name, defaults: defaults, lookup: catalog.find(id:))
      try write(Data(profile.id.utf8))
    }
  }

  struct List: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List saved profile IDs.")

    func run() throws {
      let profiles = try ModelProfileStore().profiles()
      for profile in profiles { try write(Data(profile.id.utf8)) }
    }
  }

  struct Show: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Print profile defaults as JSON.")

    @Argument(help: "Use the full <model>:<name> ID.")
    var id: String

    func run() throws {
      try write(ModelProfileStore().show(id).settings())
    }
  }

  struct Delete: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Delete a saved profile.")

    @Argument(help: "Use the full <model>:<name> ID.")
    var id: String

    func run() throws {
      try ModelProfileStore().delete(id)
    }
  }

  private static func write(_ value: Data) throws {
    try FileHandle.standardOutput.write(contentsOf: value + Data("\n".utf8))
    log.debug("profile.output_written")
  }
}
