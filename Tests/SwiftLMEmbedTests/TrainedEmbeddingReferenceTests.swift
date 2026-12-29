//
//  TrainedEmbeddingReferenceTests.swift
//  SwiftLMEmbedTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import Nimble
import SwiftLMCore
import XCTest

@testable import SwiftLMEmbed

final class TrainedEmbeddingReferenceTests: XCTestCase {
  private static let planVariable = "LMD_TRAINED_EMBEDDING_PLAN"

  func testExportsSerialFloat32References() async throws {
    let environment = ProcessInfo.processInfo.environment
    guard
      let path = environment[Self.planVariable]
        ?? environment["TEST_RUNNER_\(Self.planVariable)"]
    else { throw XCTSkip("Set \(Self.planVariable) to export trained embedding references.") }
    let plan = try JSONDecoder().decode(
      Plan.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
    expect(plan.inputs.isEmpty) == false
    for model in plan.models {
      try Self.convert(
        URL(fileURLWithPath: model.source, isDirectory: true),
        to: URL(fileURLWithPath: model.converted, isDirectory: true))
      for device in [Device.cpu, Device.gpu] {
        for precision in [Precision.float32, .bfloat16] {
          try await Device.withDefaultDevice(device) {
            try await Self.export(plan.inputs, model: model, device: device, precision: precision)
          }
        }
      }
    }
  }

  private enum Precision: String {
    case float32, bfloat16
  }

  private static func export(
    _ inputs: [String], model: Plan.Model, device: Device, precision: Precision
  ) async throws {
    let path = precision == .float32 ? model.converted : model.source
    let name = URL(fileURLWithPath: path).lastPathComponent
    let descriptor = ModelDescriptor(id: model.id, displayName: name, path: path, kind: .embedding)
    let backend = MLXEmbeddingBackend(descriptor: descriptor)
    try await backend.launch()
    defer { backend.shutdown() }

    let processor = device.deviceType == .cpu ? "cpu" : "gpu"
    var vectors: [[Float]] = []
    var tokens: [Int] = []
    for input in inputs {
      let result = try await backend.embed(inputs: [input])
      guard case .vectors(let rows) = result.output, rows.count == 1, let row = rows.first else {
        throw ExportError.unexpectedOutput(model.id)
      }
      vectors.append(row)
      tokens.append(result.realTokens)
    }
    let batch = try await backend.embed(inputs: inputs)
    guard case .vectors(let rows) = batch.output, rows.count == inputs.count,
      batch.realTokens == tokens.reduce(0, +)
    else { throw ExportError.unexpectedOutput(model.id) }
    let reference = Reference(
      model: model.id,
      dtype: precision.rawValue,
      device: processor,
      vectors: vectors,
      batchVectors: rows,
      promptTokens: tokens)
    let file = URL(fileURLWithPath: model.output)
    let suffix = "\(processor)-\(precision.rawValue).json"
    let destination =
      precision == .float32 && device.deviceType == .cpu
      ? file : file.deletingPathExtension().appendingPathExtension(suffix)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(reference).write(to: destination, options: .withoutOverwriting)
  }

  private static func convert(_ source: URL, to destination: URL) throws {
    let files = FileManager.default
    try files.createDirectory(at: destination, withIntermediateDirectories: true)
    let entries = try files.contentsOfDirectory(
      at: source, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
    var converted = 0
    for entry in entries {
      let target = destination.appendingPathComponent(entry.lastPathComponent)
      guard entry.pathExtension == "safetensors" else {
        try files.createSymbolicLink(at: target, withDestinationURL: entry)
        continue
      }
      let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: entry)
      var widened: [String: MLXArray] = [:]
      for (key, array) in arrays {
        widened[key] = array.dtype.isFloatingPoint ? array.asType(.float32) : array
      }
      try MLX.save(arrays: widened, metadata: metadata, url: target, stream: .cpu)
      converted += 1
    }
    guard converted > 0 else { throw ExportError.missingWeights(source.path) }
  }

  private struct Plan: Decodable {
    struct Model: Decodable {
      let id: String
      let source: String
      let converted: String
      let output: String
    }

    let inputs: [String]
    let models: [Model]
  }

  private struct Reference: Encodable {
    let model: String
    let dtype: String
    let device: String
    let vectors: [[Float]]
    let batchVectors: [[Float]]
    let promptTokens: [Int]

    enum CodingKeys: String, CodingKey {
      case model, dtype, device, vectors
      case batchVectors = "batch_vectors"
      case promptTokens = "prompt_tokens"
    }
  }

  private enum ExportError: Error, LocalizedError {
    case missingWeights(String)
    case unexpectedOutput(String)

    var errorDescription: String? {
      switch self {
      case .missingWeights(let path): "Add safetensors weights to \(path)."
      case .unexpectedOutput(let model): "Expected one pooled vector from \(model)."
      }
    }
  }
}
