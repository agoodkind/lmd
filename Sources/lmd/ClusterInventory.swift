//
//  ClusterInventory.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterInventory")

struct ClusterInventory: ParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "inventory",
    abstract: "Read Llama weight sizes from safetensors headers and print planner input as JSON.",
    discussion: """
      Provide --peer in layer order. Use id=bytes to enter a weight budget after reserving
      memory for the OS and activations. Use --peers to read budgets from cluster peers
      output and select entries by ID. Discovery does not enable SSH.

      Examples
      lmd cluster inventory --model /Models/TinyLlama --peer mini=4000000000 --peer studio=12000000000
      lmd cluster inventory --model /Models/TinyLlama --peers peers.json --peer mini --peer studio
      """
  )

  @Option(help: "Read config.json and model*.safetensors from this directory.")
  var model: String

  @Option(help: "Read a saved cluster peers JSON file.")
  var peers: String?

  @Option(help: "Select a peer ID or supply id=bytes. Repeat for each peer.")
  var peer: [String]

  private typealias Peer = LayerPartitionRequest.Peer
  private struct Discovery: Decodable {
    let peers: [Peer]
  }

  func run() throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterInventory", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterInventory", interval) }
    let selected = try budgets()
    let directory = URL(fileURLWithPath: model, isDirectory: true)
    let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    var inventory = try LlamaWeightInventory(configuration: config)
    for file in try ClusterWorker.weightFiles(in: directory) {
      try readHeader(file, into: &inventory)
    }
    let request = try inventory.request(peers: selected)
    _ = try request.plan()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(request)
    try FileHandle.standardOutput.write(contentsOf: data + Data("\n".utf8))
    log.notice("cluster.inventory_written")
  }

  private func budgets() throws -> [Peer] {
    var discovered: [Peer] = []
    if let peers {
      let data = try Data(contentsOf: URL(fileURLWithPath: peers))
      discovered = try JSONDecoder().decode(Discovery.self, from: data).peers
    }
    return try peer.map { value in
      if let separator = value.firstIndex(of: "=") {
        let id = String(value[..<separator])
        let size = value[value.index(after: separator)...]
        guard let bytes = Int64(size), bytes > 0 else {
          throw ValidationError("Provide a positive byte count for \(id).")
        }
        return Peer(id: id, availableBytes: bytes)
      }
      let matches = discovered.filter { $0.id == value }
      guard matches.count == 1, let match = matches.first else {
        throw ValidationError("Supply \(value)=bytes or select one matching peer in --peers.")
      }
      return match
    }
  }

  private func readHeader(_ file: URL, into inventory: inout LlamaWeightInventory) throws {
    let handle = try FileHandle(forReadingFrom: file)
    defer {
      do {
        try handle.close()
      } catch {
        log.error("cluster.shard_close_failed path=\(file.path, privacy: .public)")
      }
    }
    let prefixSize = LlamaWeightInventory.prefixSize
    guard let prefix = try handle.read(upToCount: prefixSize) else {
      throw ValidationError("Missing safetensors header in \(file.path).")
    }
    let length = try LlamaWeightInventory.headerLength(prefix)
    guard let header = try handle.read(upToCount: length), header.count == length else {
      throw ValidationError("Incomplete safetensors header in \(file.path).")
    }
    let start = UInt64(prefixSize + length)
    let end = try handle.seekToEnd()
    guard end >= start else { throw ValidationError("Truncated file at \(file.path).") }
    try inventory.add(header: header, payloadBytes: end - start)
  }
}
