//
//  LocalLoRAAdapter+Inspection.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import OSLog

extension LocalLoRAAdapter {
  public static func inspect(at url: URL, log: Logger) throws -> Self {
    let source = url.standardizedFileURL.resolvingSymlinksInPath()
    log.debug("adapter.inspecting path=\(source.path, privacy: .public)")
    guard try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
      return try inspectDirectory(source)
    }
    let data = try Data(contentsOf: source)
    let info = try GGUFLoRA(data: data, source: source)
    let bufferSizes = info.bufferSizes
    var bytes: Int64 = 0
    for size in bufferSizes {
      guard size > 0, size <= Int64.max - bytes else {
        throw Failure("LoRA size overflow.")
      }
      bytes += size
    }
    let hash = SHA256.hash(data: data)
    let digest = hash.map { String(format: "%02x", $0) }.joined()
    return Self(
      directory: source.deletingLastPathComponent(),
      sourceURL: source,
      digest: digest,
      weightBytes: bytes,
      bufferSizes: bufferSizes.sorted(by: >),
      largestShardBytes: Int64(data.count),
      shards: [Shard(url: source, hash: hash)],
      pairs: info.pairs,
      numLayers: nil,
      transposeWeights: true
    ) { try GGUFLoRA.weights($0, source: source) }
  }

  private static func assignments(
    for single: String,
    in root: URL,
    include: (String, Data) -> SHA256.Digest
  ) throws -> [String: String]? {
    let index = root.appendingPathComponent(single + ".index.json")
    if FileManager.default.fileExists(atPath: index.path) {
      struct Index: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
          case weightMap = "weight_map"
        }
      }
      guard !FileManager.default.fileExists(atPath: root.appendingPathComponent(single).path)
      else { throw Failure("Choose either one LoRA weight file or a shard index.") }
      let data = try Data(contentsOf: index)
      _ = include(index.lastPathComponent, data)
      return try JSONDecoder().decode(Index.self, from: data).weightMap
    }
    return nil
  }

  private static func inspectDirectory(_ root: URL) throws -> Self {
    let config = try Data(contentsOf: root.appendingPathComponent("adapter_config.json"))
    let settings = try Settings.read(config)
    var hash = SHA256()
    // Frame each filename and file digest so shard boundaries are unambiguous.
    func include(_ name: String, _ data: Data) -> SHA256.Digest {
      let value = SHA256.hash(data: data)
      hash.update(data: Data(name.utf8))
      hash.update(data: [UInt8(0)])
      hash.update(data: Data(value))
      return value
    }
    _ = include("lora-v1:" + settings.stem, config)
    let single = settings.stem + ".safetensors"
    let assignments = try assignments(for: single, in: root, include: include)
    let files = assignments.map { Set($0.values).sorted() } ?? [single]
    var sizes = [Int64]()
    var total: Int64 = 0
    var largest: Int64 = 0
    var tensors = [String: Tensor]()
    var shards = [Shard]()
    for name in files {
      try Task.checkCancellation()
      guard name.hasSuffix(".safetensors"), !name.contains("/"), !name.utf8.contains(0)
      else { throw Failure("Use a local LoRA shard filename.") }
      let url = root.appendingPathComponent(name)
      let data = try Data(contentsOf: url, options: .alwaysMapped)
      largest = max(largest, Int64(data.count))
      let entries = try header(data)
      for (key, tensor) in entries {
        guard tensors.updateValue(tensor, forKey: key) == nil,
          assignments == nil || assignments?[key] == name
        else { throw Failure("Check the LoRA shard assignment for \(key).") }
        let bytes = Int64(try tensor.size())
        guard bytes <= Int64.max - total else { throw Failure("LoRA size overflow.") }
        total += bytes
        sizes.append(bytes)
      }
      shards.append(Shard(url: url, hash: include(name, data)))
    }
    guard !tensors.isEmpty, (assignments?.count ?? tensors.count) == tensors.count else {
      throw Failure("Supply every indexed LoRA tensor.")
    }
    let pairs = try validatedPairs(tensors, settings: settings)
    let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
    return Self(
      directory: root,
      sourceURL: root,
      digest: digest,
      weightBytes: total,
      bufferSizes: sizes.sorted(by: >),
      largestShardBytes: largest,
      shards: shards,
      pairs: pairs,
      numLayers: settings.numLayers,
      transposeWeights: settings.peft
    ) { try MLX.loadArrays(data: $0) }
  }
}
