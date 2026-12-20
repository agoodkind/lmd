//
//  InferenceTrainedEmbeddings+References.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceTrainedReferences")

extension InferenceTrainedEmbeddings {
  private struct ExportPlan: Encodable {
    struct Model: Encodable {
      let id: String
      let source: String
      let converted: String
      let output: String
    }

    let inputs: [String]
    let models: [Model]
  }

  static func referenceFile(_ repo: String, in directory: URL) -> URL {
    directory.appending(component: "reference-\(slug(repo)).json")
  }

  static func exists(_ checkpoint: InferenceCheckpoint) -> Bool {
    var isDirectory: ObjCBool = false
    return FileManager.default.fileExists(atPath: checkpoint.localPath, isDirectory: &isDirectory)
      && isDirectory.boolValue
  }

  static func exportReferences(
    _ checkpoints: [InferenceCheckpoint],
    root: URL,
    work: URL,
    references: URL,
    configuration: String
  ) throws {
    let existing = checkpoints.filter { exists($0) }
    guard !existing.isEmpty else { return }
    let staging = work.appending(component: "trained-reference")
    try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
    try FileManager.default.createDirectory(at: references, withIntermediateDirectories: true)
    let models = existing.map { checkpoint in
      ExportPlan.Model(
        id: checkpoint.repo,
        source: checkpoint.localPath,
        converted: staging.appending(path: "models/\(checkpoint.repo)").path,
        output: referenceFile(checkpoint.repo, in: references).path)
    }
    let plan = staging.appending(component: "plan.json")
    try JSONEncoder().encode(ExportPlan(inputs: inputs, models: models)).write(to: plan)
    log.notice("trained.reference_export_started count=\(models.count, privacy: .public)")
    _ = try InferenceProcess.run(
      URL(fileURLWithPath: "/usr/bin/env"),
      ["make", "test", "CONFIG=\(configuration)"],
      directory: root,
      environment: [planVariable: plan.path, "LMD_TEST_FILTER": exporterTest],
      output: work.appending(component: "export-trained-reference.log"))
    for model in models where !FileManager.default.fileExists(atPath: model.output) {
      throw InferenceFailure(
        "The \(exporterTest) exporter did not write \(model.output). Read export-trained-reference.log."
      )
    }
  }

  private struct WidthConfiguration: Decodable {
    struct Text: Decodable {
      let hiddenSize: Int?
      let embeddingDim: Int?
    }

    let modelType: String
    let hiddenSize: Int?
    let textConfig: Text?
  }

  static func expectedWidth(_ directory: URL) throws -> Int {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let file = directory.appending(component: "config.json")
    let config = try decoder.decode(WidthConfiguration.self, from: Data(contentsOf: file))
    let width: Int?
    if config.modelType == "embedding_gemma2" {
      width = config.textConfig?.embeddingDim
    } else {
      width = config.textConfig?.hiddenSize ?? config.hiddenSize
    }
    guard let width, width > 0 else {
      throw InferenceFailure("Cannot read the embedding width from \(file.path).")
    }
    return width
  }
}
