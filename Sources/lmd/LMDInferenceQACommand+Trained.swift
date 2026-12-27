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
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceQATrained")

struct InferenceRunSettings: Sendable {
  let configuration: String
  let memoryWatchSeconds: Int
  let reserveBytes: Int64
  let manifest: InferenceCheckpointManifest?
}

// MARK: - LMDInferenceQACommand

extension LMDInferenceQACommand {
  static let trainedSuites = TrainedSuite.allCases.map(\.rawValue)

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
    build: InferenceBuild,
    fixtures: URL,
    evidence: URL,
    settings: InferenceRunSettings
  ) async throws {
    guard let manifest = settings.manifest else {
      throw InferenceFailure("Pass --checkpoints to run \(name).")
    }
    guard let suite = TrainedSuite(rawValue: name) else {
      throw InferenceFailure("Unknown trained suite \(name).")
    }
    let checkpoints = try suite.repos.map(manifest.downloaded)
    log.notice(
      "inference.trained_suite_started suite=\(name, privacy: .public) count=\(checkpoints.count, privacy: .public)"
    )
    let work = fixtures.deletingLastPathComponent()
    let references = evidence.appending(component: "references")
    var checks = InferenceChecks()
    let report = evidence.appending(component: "checks.json")
    do {
      if suite == .embeddings {
        try await checks.attempt("references") {
          try InferenceTrainedEmbeddings.exportReferences(
            checkpoints,
            root: build.root,
            work: work,
            references: references,
            configuration: settings.configuration)
        }
      }
      try await checks.attempt(name) {
        let broker = try InferenceBroker(build: build, work: work.appending(component: name))
        try await verifyInBroker(
          broker,
          fixtures: fixtures,
          evidence: evidence.appending(component: name),
          suite: name,
          checkpoints: checkpoints
        ) { context in
          try await suite.run(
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

// MARK: - TrainedSuite

private enum TrainedSuite: String, CaseIterable {
  case embeddings = "trained-embeddings"
  case rerankers = "trained-rerankers"

  var repos: [String] {
    switch self {
    case .embeddings: InferenceTrainedEmbeddings.repos
    case .rerankers: InferenceTrainedRerankers.repos
    }
  }

  func run(
    context: InferenceContext,
    checkpoints: [InferenceCheckpoint],
    references: URL,
    reserveBytes: Int64
  ) async throws {
    let catalog = try await context.request("/v1/models", label: "trained-catalog").dList("data")
    var checks = InferenceChecks()
    for checkpoint in checkpoints {
      try await checks.attempt(checkpoint.repo) {
        let label = InferenceTrainedEmbeddings.slug(checkpoint.repo)
        try await admit(checkpoint, context: context, label: label, reserveBytes: reserveBytes)
        try discover(checkpoint.repo, in: catalog)
        try await withInferenceModel(checkpoint.repo) {
          switch self {
          case .embeddings:
            try await InferenceTrainedEmbeddings.verify(
              checkpoint, checker: .init(context: context), references: references)
          case .rerankers:
            try await InferenceTrainedRerankers.verify(checkpoint, label: label, context: context)
          }
        } unload: {
          _ = try await context.request(
            "/api/v1/models/unload",
            label: "\(label)-unload",
            body: .object(["model": .string(checkpoint.repo)]))
        }
      }
    }
    let report =
      self == .embeddings ? "trained-embedding-checks.json" : "trained-reranker-checks.json"
    try checks.finish(at: context.evidence.appending(component: report))
    log.notice("inference.trained_suite_verified suite=\(rawValue, privacy: .public)")
  }

  private func admit(
    _ checkpoint: InferenceCheckpoint, context: InferenceContext, label: String, reserveBytes: Int64
  ) async throws {
    let present = InferenceTrainedEmbeddings.exists(checkpoint)
    var estimate: Int64?
    if present {
      let body: JSONValue = .object([
        "model": .string(checkpoint.repo), "estimate_only": .bool(true),
      ])
      let reply = try await context.request(
        "/api/v1/models/load", label: "\(label)-estimate", body: body)
      estimate = Int64(try reply.dInt("reservation_bytes"))
    }
    let memory = InferenceAdmission.MemoryReading(
      availableBytes: try InferenceProcess.availableMemory(),
      pressureLevel: try InferenceProcess.memoryPressure())
    let admission = InferenceAdmission.decide(
      checkpoint: checkpoint,
      pathExists: present,
      estimateBytes: estimate,
      memory: memory,
      reserveBytes: reserveBytes)
    let record = context.evidence.appending(component: "admission-\(label).json")
    try admission.save(to: record)
    if let limit = admission.blockingLimit {
      throw InferenceFailure(
        "Skipped \(checkpoint.repo) at the \(limit.rawValue) limit. See \(record.path).")
    }
  }

  private func discover(_ repo: String, in catalog: [JSONValue]) throws {
    let kind = self == .embeddings ? "embedding" : "chat"
    guard let row = try catalog.first(where: { try $0.dString("id") == repo }),
      try row.dString("kind") == kind
    else {
      let expected = self == .embeddings ? "an embedding" : "a chat model"
      throw InferenceFailure("The broker catalog does not list \(repo) as \(expected).")
    }
  }
}
