//
//  LMDQuantizeCommand.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-13.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import MLX
import SwiftLMBackend

private let log = AppLogger.logger(category: "LMDQuantizeCommand")

// MARK: - LMDQuantizeCommand

struct LMDQuantizeCommand: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "quantize",
    abstract: "Write and verify a quantized copy of a local MLX text model."
  )

  @Argument(help: "Local MLX model ID or directory containing floating-point safetensors.")
  var model: String

  @Argument(help: "New model directory outside the source directory.")
  var output: String

  @Option(help: "Choose affine, mxfp4, mxfp8 or nvfp4.")
  var mode = "affine"

  @Option(help: "Bits per weight. Affine defaults to 4.")
  var bits: Int?

  @Option(help: "Weights per quantization group. Affine defaults to 64.")
  var groupSize: Int?

  func run() async throws {
    let quantizer = try ChatModelQuantizer(mode: mode, bits: bits, groupSize: groupSize)
    let source = try localMLXDirectory(model).resolvingSymlinksInPath()
    let destination = URL(fileURLWithPath: output, isDirectory: true)
      .standardizedFileURL.resolvingSymlinksInPath()
    let manager = FileManager.default
    guard !manager.fileExists(atPath: destination.path),
      !destination.pathComponents.starts(with: source.pathComponents)
    else {
      throw ValidationError("Choose a new output directory outside the source model.")
    }

    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("WriteQuantizedModel")
    defer { signposter.endInterval("WriteQuantizedModel", interval) }
    let checkpoint = try inspect(source)
    let work = destination.deletingLastPathComponent()
      .appendingPathComponent(".lmd-quantize-\(UUID().uuidString)", isDirectory: true)
    try manager.createDirectory(at: work, withIntermediateDirectories: false)
    log.info("quantization.staging directory=\(work.path, privacy: .public)")
    defer {
      do {
        try manager.removeItem(at: work)
      } catch {
        log.error("quantization.cleanup_failed path=\(work.path, privacy: .public)")
      }
    }
    let staged = work.appendingPathComponent("model", isDirectory: true)
    let executor = GPUThread(name: "io.goodkind.lmd.gpu.quantize")
    try await withTaskExecutorPreference(executor) {
      try await quantizer.convert(from: checkpoint, to: staged)
    }
    try Task.checkCancellation()
    try manager.moveItem(at: staged, to: destination)
    log.notice("quantization.saved directory=\(destination.path, privacy: .public)")
    try FileHandle.standardOutput.write(contentsOf: Data("\(destination.path)\n".utf8))
  }

  private func inspect(_ source: URL) throws -> ChatModelQuantizer.Source {
    let files = try FileManager.default.contentsOfDirectory(
      at: source, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)
    let config = try Data(contentsOf: source.appendingPathComponent("config.json"))
    var types: [String: DType] = [:]
    for file in files where file.pathExtension == "safetensors" {
      try Task.checkCancellation()
      // MLX reads only the header until an operation evaluates a tensor.
      for (name, tensor) in try MLX.loadArrays(url: file) {
        if let previous = types.updateValue(tensor.dtype, forKey: name), previous != tensor.dtype {
          throw ValidationError("Check the conflicting tensor types for \(name).")
        }
      }
    }
    return try ChatModelQuantizer.Source(
      directory: source, configuration: config, tensorTypes: types)
  }
}
