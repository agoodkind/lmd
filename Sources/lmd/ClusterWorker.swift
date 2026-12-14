//
//  ClusterWorker.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import MLX
import SwiftLMBackend
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterWorker")

struct ClusterWorker: ParsableCommand {
  static let transportVersion = 1
  static let configuration = CommandConfiguration(
    commandName: "worker",
    abstract: "Evaluate a Llama or Qwen2 partition for a single session.",
    shouldDisplay: false
  )

  struct Request: Codable {
    let model: String
    let cpu: Bool
    let partition: LlamaPartition
    let transportVersion: Int?
    let transfer: Transfer?
    var ring: ClusterRingLink.Rank?
  }

  struct Transfer: Codable {
    let promptLength: Int
    let decodeSteps: Int?
  }

  struct Ready: Codable, Equatable {
    let checkpoint: Data
    let contextLength: Int
    let vocabularySize: Int
    let stopTokens: Set<Int32>
    let transportVersion: Int?
    let cache: LlamaPartitionCache?
  }

  struct Step: Codable {
    let input: LlamaPartition.Payload
    let position: Int
    let returnLogits: Bool
  }

  struct Reply: Codable {
    let output: LlamaPartition.Payload
    let computeMS: Double
  }

  struct CodingTimes: Codable {
    let encodingMS: Double
    let decodingMS: Double
  }

  func run() throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterWorker", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterWorker", interval) }
    let channel = ClusterChannel(input: .standardInput, output: .standardOutput)
    guard let request = try channel.receive(Request.self) else {
      throw ValidationError("Provide a partition request on standard input.")
    }
    if let version = request.transportVersion, version != Self.transportVersion {
      throw ValidationError("Use matching versions of lmd to measure transport.")
    }
    try Device.withDefaultDevice(request.cpu ? .cpu : .gpu) {
      let (session, digest) = try openSession(request)
      let layout = try request.transfer.map { transfer in
        try session.prepareTransfer(
          checkpoint: digest, promptLength: transfer.promptLength, decodeSteps: transfer.decodeSteps
        )
      }
      if let layout { _ = try ClusterFrame.prefix(for: layout.tensorBytes) }
      try channel.send(
        Ready(
          checkpoint: digest,
          contextLength: session.contextLength,
          vocabularySize: session.vocabularySize,
          stopTokens: session.stopTokens,
          transportVersion: request.transportVersion,
          cache: layout
        ))
      let measured = request.transportVersion != nil
      if measured { try channel.echoProbes() }
      if let layout, request.transfer?.decodeSteps != nil {
        try channel.restoreCache(layout, into: session)
      }
      let link = try request.ring.map { try ClusterRingLink($0, channel: channel) }
      while try evaluate(session, channel: channel, measured: measured, link: link) {
        if let layout, request.transfer?.decodeSteps == nil {
          try channel.exportCache(layout, layers: request.partition.layers, from: session)
          break
        }
      }
    }
    log.info("cluster.worker_finished")
  }

  private func evaluate(
    _ session: LlamaPartition.Session,
    channel: ClusterChannel,
    measured: Bool,
    link: ClusterRingLink?
  ) throws -> Bool {
    if let link { return try link.evaluate(session, channel: channel) }
    guard let (step, received) = try channel.receiveTimed(Step.self) else { return false }
    let start = ContinuousClock.now
    let result = try session.forward(step.input, position: step.position)
    let output: LlamaPartition.Payload
    if case .logits(let logits) = result, !step.returnLogits {
      output = .tokens([try Self.bestToken(logits)])
    } else {
      output = result
    }
    let elapsed = (ContinuousClock.now - start) / .milliseconds(1)
    let sent = try channel.send(Reply(output: output, computeMS: elapsed))
    if measured {
      try channel.send(CodingTimes(encodingMS: sent.elapsedMS, decodingMS: received.elapsedMS))
    }
    return true
  }

  struct Checkpoint {
    let config: Data
    let generation: Data?
    let digest: Data

    init(
      model: String,
      loadShard: (Data) throws -> Void = { _ in
        // The coordinator only needs the digest when every worker runs over SSH.
      }
    ) throws {
      let directory = URL(fileURLWithPath: model, isDirectory: true)
      config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
      generation = try ClusterWorker.generationConfiguration(in: directory)
      let shards = try ClusterWorker.weightFiles(in: directory)
      digest = try ClusterCheckpoint.digest(
        configuration: config,
        shards: shards,
        generationConfiguration: generation,
        mapShard: { try Data(contentsOf: $0, options: .alwaysMapped) },
        loadShard: loadShard)
    }
  }

  private static func generationConfiguration(in directory: URL) throws -> Data? {
    do {
      return try Data(contentsOf: directory.appendingPathComponent("generation_config.json"))
    } catch CocoaError.fileReadNoSuchFile {
      return nil
    }
  }

  static func bestToken(_ logits: [Float]) throws -> Int32 {
    guard logits.allSatisfy(\.isFinite),
      let best = logits.indices.max(by: { logits[$0] < logits[$1] }),
      let token = Int32(exactly: best)
    else { throw ValidationError("The final worker did not produce finite logits.") }
    return token
  }

  static func weightFiles(in directory: URL) throws -> [URL] {
    let files = try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil
    )
    let shards = files.filter { file in
      file.pathExtension == "safetensors" && file.lastPathComponent.hasPrefix("model")
    }
    guard !shards.isEmpty else {
      throw ValidationError("Provide model*.safetensors weights in \(directory.path).")
    }
    return shards
  }

  private func openSession(_ request: Request) throws -> (LlamaPartition.Session, Data) {
    var weights: [String: MLXArray] = [:]
    let checkpoint = try Checkpoint(model: request.model) { mapped in
      // MLX keeps the mapped Data until it evaluates the shard's lazy tensors.
      let arrays = try MLX.loadArrays(data: mapped)
      try weights.merge(arrays) { _, _ in
        throw ValidationError("Remove duplicate weights from the model shards.")
      }
    }
    let session = try LlamaPartition.Session(
      partition: request.partition,
      configuration: checkpoint.config,
      weights: weights,
      generationConfiguration: checkpoint.generation
    )
    return (session, checkpoint.digest)
  }
}
