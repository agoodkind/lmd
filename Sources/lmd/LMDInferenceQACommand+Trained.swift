//
//  LMDInferenceQACommand+Trained.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation

private let log = AppLogger.logger(category: "InferenceQATrained")

struct InferenceRunSettings: Sendable {
  let configuration: String
  let memoryWatchSeconds: Int
  let reserveBytes: Int64
  let manifest: InferenceCheckpointManifest?
}

// MARK: - LMDInferenceQACommand

extension LMDInferenceQACommand {
  static let trainedSuites = [InferenceTrainedEmbeddings.suite]

  func select(from available: [String], defaults: [String]) throws -> [String] {
    let requested = suite.isEmpty ? defaults : suite
    if checkpoints == nil, requested.contains(where: Self.trainedSuites.contains) {
      throw ValidationError("Pass --checkpoints to select a trained suite.")
    }
    guard requested.allSatisfy(available.contains), Set(requested).count == requested.count else {
      throw ValidationError("Select distinct suites listed by lmd qa inference --list-suites.")
    }
    return available.filter(requested.contains)
  }

  func configure() throws -> InferenceRunSettings {
    guard ["Debug", "Release"].contains(buildConfiguration) else {
      throw ValidationError("Select Debug or Release.")
    }
    guard reserveGiB > 0, memoryWatchSeconds > 0 else {
      throw ValidationError("Pass positive --reserve-gib and --memory-watch-seconds values.")
    }
    let folder = URL(fileURLWithPath: scratch, isDirectory: true).standardizedFileURL
    var isDirectory: ObjCBool = false
    guard FileManager.default.fileExists(atPath: folder.path, isDirectory: &isDirectory),
      isDirectory.boolValue
    else { throw ValidationError("Create the scratch folder \(folder.path) before the run.") }
    InferenceProcess.useScratch(folder)
    let manifest = try checkpoints.map { path in
      try InferenceCheckpointManifest(contentsOf: URL(fileURLWithPath: path))
    }
    return InferenceRunSettings(
      configuration: buildConfiguration,
      memoryWatchSeconds: memoryWatchSeconds,
      reserveBytes: Int64(reserveGiB) * InferenceProcess.bytesPerGiB,
      manifest: manifest)
  }

  static func runTrainedSuite(
    _ name: String,
    root: URL,
    fixtures: URL,
    evidence: URL,
    settings: InferenceRunSettings
  ) async throws {
    guard let manifest = settings.manifest else {
      throw InferenceFailure("Pass --checkpoints to run \(name).")
    }
    let checkpoints = try InferenceTrainedEmbeddings.repos.map(manifest.downloaded)
    log.notice(
      "inference.trained_suite_started suite=\(name, privacy: .public) count=\(checkpoints.count, privacy: .public)"
    )
    let work = fixtures.deletingLastPathComponent()
    let references = evidence.appending(component: "references")
    var checks = InferenceChecks()
    let report = evidence.appending(component: "checks.json")
    do {
      try await checks.attempt("references") {
        try InferenceTrainedEmbeddings.exportReferences(
          checkpoints,
          root: root,
          work: work,
          references: references,
          configuration: settings.configuration)
      }
      try await checks.attempt(name) {
        let broker = try InferenceBroker(
          root: root,
          work: work.appending(component: name),
          configuration: settings.configuration)
        try await verifyInBroker(
          broker,
          fixtures: fixtures,
          evidence: evidence.appending(component: name),
          suite: name,
          checkpoints: checkpoints
        ) { context in
          try await InferenceTrainedEmbeddings.run(
            context: context,
            checkpoints: checkpoints,
            references: references,
            reserveBytes: settings.reserveBytes)
        }
      }
    } catch {
      let failure = error
      do { try checks.save(to: report) } catch {
        log.error(
          "inference.trained_report_failed error=\(error.localizedDescription, privacy: .public)")
      }
      throw failure
    }
    try checks.finish(at: report)
  }
}
