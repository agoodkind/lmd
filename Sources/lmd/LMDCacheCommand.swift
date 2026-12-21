//
//  LMDCacheCommand.swift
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

private let log = AppLogger.logger(category: "CacheCommand")

struct LMDCacheCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "cache",
    abstract: "Inspect or clear disk snapshots and live prompt caches.",
    subcommands: [List.self, Clear.self, Live.self]
  )

  struct List: ParsableCommand {
    static let configuration = CommandConfiguration(
      abstract: "List snapshot counts and bytes per model on disk."
    )

    func run() throws {
      let models = ModelCatalog(roots: ModelCatalog.defaultRoots).allModels()
      let rows = try PromptSnapshotStore().list(models: models)
      if rows.isEmpty {
        try write("snapshots=0 bytes=0")
        return
      }
      for row in rows {
        try write("\(row.model)  snapshots=\(row.count) bytes=\(row.bytes)")
      }
    }
  }

  struct Live: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
      abstract: "Print live cache statistics for a loaded model. Profiles share the base cache."
    )

    @Argument(help: "Select a loaded chat model or profile.")
    var model: String

    @Flag(help: "Clear this model's in-memory and disk prompt cache after confirmation.")
    var clear = false

    func run() async throws {
      if clear {
        try write(
          "This clears RAM and disk prompts for \(model) and its profiles. Type yes to confirm.")
        guard readLine() == "yes" else {
          try write("Canceled.")
          return
        }
      }
      let client = try BrokerClient()
      defer { client.close() }
      do {
        let data = try await client.promptCache(model: model, clear: clear)
        try FileHandle.standardOutput.write(contentsOf: data + Data("\n".utf8))
      } catch let error as BrokerError {
        throw ValidationError(error.message)
      }
    }
  }

  struct Clear: ParsableCommand {
    static let configuration = CommandConfiguration(
      abstract:
        "Delete one model’s disk snapshots after confirmation. In-memory caches remain active."
    )

    @Argument(help: "Choose one local chat model by ID, name, slug or path.")
    var model: String

    func run() throws {
      let models = ModelCatalog(roots: ModelCatalog.defaultRoots).allModels()
      let removed = try PromptSnapshotStore().clear(model: model, models: models) { usage in
        try write(
          "This deletes \(usage.count) disk snapshots (\(usage.bytes) bytes) for \(usage.model).")
        try write("SwiftLM keeps its in-memory cache. Type yes to confirm.")
        return readLine() == "yes"
      }
      guard let removed else {
        try write("Canceled. The cache did not change.")
        return
      }
      try write(
        "Removed \(removed.count) disk snapshots (\(removed.bytes) bytes) for \(removed.model).")
    }
  }

  private static func write(_ line: String) throws {
    try FileHandle.standardOutput.write(contentsOf: Data((line + "\n").utf8))
    log.debug("cache.output_written")
  }
}
