//
//  LMDExportPrefillCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "LMDExportPrefillCommand")

// MARK: - LMDExportPrefillCommand

struct LMDExportPrefillCommand: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "export-prefill",
    abstract: "Compile a Core ML prompt encoder in a local model directory."
  )

  @Argument(help: "Local MLX model ID or directory.")
  var model: String

  @Option(help: "Number of prompt tokens for Core ML to process before MLX decodes the suffix.")
  var tokens: Int

  mutating func run() throws {
    guard tokens > 0 else {
      throw ValidationError("Specify a positive prefix length with --tokens.")
    }
    let directory = try modelDirectory()
    let exporter = try resolveSiblingBinary("swiftlm/SwiftLM")
    guard FileManager.default.isExecutableFile(atPath: exporter.path) else {
      throw ValidationError("Install SwiftLM at \(exporter.path) with make install.")
    }
    let process = Process()
    process.executableURL = exporter
    process.currentDirectoryURL = exporter.deletingLastPathComponent()
    process.arguments = ["--model", directory.path, "--export-prefill", String(tokens)]
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ExportPrefill")
    defer { signposter.endInterval("ExportPrefill", interval) }
    log.info("prefill.export_started")
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
      log.error("prefill.export_failed status=\(process.terminationStatus, privacy: .public)")
      throw ExitCode(process.terminationStatus)
    }
    log.notice("prefill.export_completed directory=\(directory.path, privacy: .public)")
  }

  private func modelDirectory() throws -> URL {
    let local = URL(fileURLWithPath: model, isDirectory: true).standardizedFileURL
    if FileManager.default.fileExists(atPath: local.appendingPathComponent("config.json").path) {
      return local
    }
    let catalog = ModelCatalog(roots: ModelCatalog.defaultRoots)
    guard let match = ModelCatalog.Index(catalog: catalog).find(id: model),
      FileManager.default.fileExists(atPath: "\(match.path)/config.json")
    else {
      throw ValidationError("Specify a local MLX model ID or a directory with config.json.")
    }
    return URL(fileURLWithPath: match.path, isDirectory: true)
  }
}
