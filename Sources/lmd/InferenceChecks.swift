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

struct InferenceModelCleanupFailure: LocalizedError {
  let errorDescription: String?

  init(_ message: String) { errorDescription = message }
}

// MARK: - Model cleanup

func withInferenceModel<Result>(
  _ label: String,
  operation: () async throws -> Result,
  unload: () async throws -> Void
) async throws -> Result {
  let result: Result
  do {
    result = try await operation()
  } catch {
    let failure = error
    try Task.checkCancellation()
    if failure is InferenceRunInterruption || failure is CancellationError { throw failure }
    try await unloadInferenceModel(label, primary: failure, unload: unload)
    throw failure
  }
  try await unloadInferenceModel(label, primary: nil, unload: unload)
  return result
}

private func unloadInferenceModel(
  _ label: String, primary: Error?, unload: () async throws -> Void
) async throws {
  log.debug("inference.unloading_model label=\(label, privacy: .public)")
  do { try await unload() } catch {
    let failure = "\(label) unload failed. \(error.localizedDescription)"
    let message = [primary?.localizedDescription, failure].compactMap(\.self).joined(
      separator: "\n")
    if error is InferenceRunInterruption || error is CancellationError {
      throw InferenceRunInterruption(message)
    }
    throw InferenceModelCleanupFailure(message)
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
    } catch let cleanup as InferenceModelCleanupFailure {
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
