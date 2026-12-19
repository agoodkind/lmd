//
//  InferenceChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceChecks")

struct InferenceRunInterruption: LocalizedError {
  let errorDescription: String?

  init(_ message: String) { errorDescription = message }
}

// MARK: - InferenceWorkspaceCleanupFailure

struct InferenceWorkspaceCleanupFailure: LocalizedError {
  let errorDescription: String?

  init(_ message: String, primary: Error?) {
    errorDescription = [primary?.localizedDescription, message].compactMap(\.self).joined(
      separator: "\n")
  }
}

// MARK: - InferenceChecks

struct InferenceChecks {
  struct Outcome: Encodable {
    let check: String
    let failure: String?
  }

  private(set) var outcomes: [Outcome] = []

  mutating func attempt(_ name: String, _ operation: () async throws -> Void) async throws {
    try Task.checkCancellation()
    let failure: String?
    do {
      try await operation()
      failure = nil
    } catch let interruption as InferenceRunInterruption {
      throw interruption
    } catch let cleanup as InferenceWorkspaceCleanupFailure {
      throw cleanup
    } catch {
      try Task.checkCancellation()
      if error is CancellationError { throw error }
      failure = error.localizedDescription
      log.error(
        "inference.check_failed check=\(name, privacy: .public) error=\(error.localizedDescription, privacy: .public)"
      )
    }
    outcomes.append(Outcome(check: name, failure: failure))
  }

  func requireSuccess() throws {
    let failures = outcomes.compactMap { outcome in
      outcome.failure.map { "\(outcome.check). \($0)" }
    }
    guard failures.isEmpty else { throw InferenceFailure(failures.joined(separator: "\n")) }
  }

  func save(to path: URL) throws {
    log.debug("inference.saving_checks path=\(path.path, privacy: .public)")
    try JSONEncoder().encode(outcomes).write(to: path, options: .atomic)
  }

  func finish(at path: URL) throws {
    do { try save(to: path) } catch {
      let reportFailure = error
      do { try requireSuccess() } catch {
        throw InferenceFailure(
          "\(error.localizedDescription) Report failed. \(reportFailure.localizedDescription)")
      }
      throw reportFailure
    }
    try requireSuccess()
  }
}
