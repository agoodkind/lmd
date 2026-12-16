//
//  DecisionMemory.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import SwiftLMControl
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "DecisionMemory")
private let signposter = AppLogger.signposter(category: "Performance")

func decisionMemory(_ model: ModelDescriptor, config: ModelLoadConfig) throws -> ChatMemoryEstimate?
{
  guard !model.path.lowercased().hasSuffix(".gguf") else { return nil }
  let directory = URL(fileURLWithPath: model.path, isDirectory: true)
  let interval = signposter.beginInterval("decision.estimate")
  defer { signposter.endInterval("decision.estimate", interval) }
  do {
    let files = FileManager.default
    let joint = directory.appendingPathComponent("joint_head_config.json")
    let tensors = directory.appendingPathComponent("joint_head.safetensors")
    let decision = directory.appendingPathComponent("decision_config.json")
    let readout = directory.appendingPathComponent("readout.safetensors")
    let metadata = directory.appendingPathComponent("config.json")

    if let estimate = try ChatMemoryEstimate.estimateD1(
      directory: directory,
      modelBytes: model.sizeBytes,
      contextLength: config.contextLength,
      options: config.chat)
    {
      return estimate
    }

    // A partially installed Clef head must fail before another model loads.
    if files.fileExists(atPath: joint.path) || files.fileExists(atPath: tensors.path) {
      guard !files.fileExists(atPath: readout.path) else {
        throw ChatMemoryEstimate.EstimationError.invalid("Use only one decision head.")
      }
      let bytes = try decisionFileSize(tensors, maximum: model.sizeBytes)
      let settings = try decisionMetadata(joint, maximum: model.sizeBytes)
      return try ChatMemoryEstimate.estimateDecisionHead(
        metadata: decisionMetadata(metadata, maximum: model.sizeBytes),
        head: .clef(configuration: settings, weightBytes: bytes),
        modelBytes: model.sizeBytes,
        contextLength: config.contextLength,
        options: config.chat)
    }
    if files.fileExists(atPath: decision.path),
      let estimate = try ChatMemoryEstimate.estimateDecision(
        metadata: Data(contentsOf: metadata),
        decision: Data(contentsOf: decision),
        modelBytes: model.sizeBytes,
        contextLength: config.contextLength,
        options: config.chat)
    {
      guard files.isReadableFile(atPath: readout.path) else {
        throw ChatMemoryEstimate.EstimationError.invalid(
          "Install readout.safetensors beside the model.")
      }
      return estimate
    }
    guard try isOpenJevCandidate(directory) else { return nil }
    return try ChatMemoryEstimate.estimateDecisionHead(
      metadata: decisionMetadata(metadata, maximum: model.sizeBytes),
      head: .openJev,
      modelBytes: model.sizeBytes,
      contextLength: config.contextLength,
      options: config.chat)
  } catch {
    log.error("decision.estimate_failed model=\(model.id, privacy: .public)")
    throw BrokerError(kind: .invalidRequest, message: "Check the decision checkpoint. \(error)")
  }
}

private func isOpenJevCandidate(_ directory: URL) throws -> Bool {
  if ChatMemoryEstimate.hasOpenJevName(directory) { return true }
  let marker = directory.appendingPathComponent("helper/shim.py")
  guard FileManager.default.fileExists(atPath: marker.path) else { return false }
  return try marker.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey])
    .isRegularFile == true
}

private func decisionFileSize(_ file: URL, maximum: Int64) throws -> Int64 {
  let resolved = file.resolvingSymlinksInPath()
  let info = try resolved.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
  guard info.isRegularFile == true, let size = info.fileSize, size > 0, Int64(size) <= maximum,
    FileManager.default.isReadableFile(atPath: resolved.path)
  else {
    throw ChatMemoryEstimate.EstimationError.invalid(
      "Check the size and permissions of \(file.lastPathComponent).")
  }
  return Int64(size)
}

private func decisionMetadata(_ url: URL, maximum: Int64) throws -> Data {
  let size = try decisionFileSize(url, maximum: maximum)
  let data = try Data(contentsOf: url, options: .mappedIfSafe)
  guard data.count == size else {
    throw ChatMemoryEstimate.EstimationError.invalid(
      "The decision metadata changed during loading.")
  }
  return data
}
