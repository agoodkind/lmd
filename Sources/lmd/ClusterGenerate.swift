//
//  ClusterGenerate.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import SwiftLMControl
import Synchronization

private let log = AppLogger.logger(category: "ClusterGenerate")

struct ClusterGenerate: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "generate",
    abstract: "Generate token IDs with a cluster loaded by lmd load --cluster.",
    discussion: """
      Provide prompt IDs after the model, or use --batch to read one JSON array of
      token ID arrays per line from standard input. Each reply is a JSON array
      with one result per prompt in input order.

      lmd cluster generate example 1 42
      lmd cluster generate example --batch < prompts.jsonl
      """
  )

  @Argument(help: "Select a loaded cluster model or its assigned identifier.")
  var model: String

  @Flag(help: "Read batches of prompts as JSON lines from standard input.")
  var batch = false

  @Argument(help: "Provide the prompt as nonnegative integer token IDs.")
  var tokens: [Int32] = []

  func validate() throws {
    guard batch == tokens.isEmpty, tokens.allSatisfy({ $0 >= 0 }) else {
      throw ValidationError("Provide nonnegative prompt IDs or use --batch without prompt IDs.")
    }
  }

  func run() throws {
    let session = try Session(model: model)
    defer { session.client.close() }
    let interrupts = [SIGINT, SIGTERM].map { number in
      let previous = signal(number, SIG_IGN)
      let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
      source.setEventHandler { session.cancel(signal: number) }
      source.activate()
      return (source, previous)
    }
    defer {
      for (source, previous) in interrupts {
        source.cancel()
        signal(Int32(source.handle), previous)
      }
    }
    do {
      if batch {
        try ClusterBatchInput.read(pool: session.pool, consume: session.submit)
      } else {
        try session.submit([tokens])
      }
      try session.checkCancellation()
    } catch {
      try session.checkCancellation()
      if let failure = error as? BrokerError { throw ValidationError(failure.message) }
      throw error
    }
  }

  // The existing batch reader and writer poll the pool for cancellation.
  // Only the broker starts workers. The CLI keeps one active XPC request per input line.
  private final class Session: Sendable {
    let client: BrokerClient
    let pool = ClusterWorkerPool()
    private let model: String
    private let active = Mutex<Task<Data, Error>?>(nil)

    init(model: String) throws {
      self.model = model
      client = try BrokerClient()
    }

    func cancel(signal: Int32) {
      pool.cancel(signal: signal)
      let request = active.withLock { $0 }
      request?.cancel()
      // Closing also interrupts the initial XPC acknowledgement.
      client.close()
    }

    func checkCancellation() throws {
      if let number = pool.cancellationSignal {
        let signalExitBase: Int32 = 128
        throw ExitCode(signalExitBase + number)
      }
      try Task.checkCancellation()
    }

    func submit(_ prompts: [[Int32]]) throws {
      try checkCancellation()
      let signposter = AppLogger.signposter(category: "Performance")
      let interval = signposter.beginInterval("ClusterGenerate", id: signposter.makeSignpostID())
      defer { signposter.endInterval("ClusterGenerate", interval) }

      let request = try active.withLock { current in
        try checkCancellation()
        let pending = Task { [client, model] in
          try await client.clusterInfer(model: model, prompts: prompts)
        }
        current = pending
        return pending
      }
      defer { active.withLock { $0 = nil } }
      var reply = try runBlocking { try await request.value }.get()
      try checkCancellation()
      let newline: UInt8 = 10
      if reply.last != newline { reply.append(newline) }
      try ClusterBatchOutput.write(reply, pool: pool)
      log.debug("cluster.batch_received")
    }
  }
}
