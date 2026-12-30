//
//  LMDCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-10.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation

// MARK: - LMDCommand

@main
struct LMDCommand: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "lmd",
    abstract: "Serve local video models and NVIDIA embeddings.",
    version: Bundle.main.infoDictionary?["LMDReleaseTag"] as? String ?? "development",
    subcommands: [
      LMDServeCommand.self,
      LMDListCommand.self,
      LMDStatusCommand.self,
      LMDLoadCommand.self,
      LMDUnloadCommand.self,
      LMDEmbedCommand.self,
      LMDPullCommand.self,
      LMDRmCommand.self,
    ]
  )

  static func main() async {
    AppLogger.bootstrap(subsystem: "io.goodkind.lmd")
    await main(Array(CommandLine.arguments.dropFirst()))
  }

  mutating func run() throws {
    throw CleanExit.helpRequest()
  }
}
