//
//  ChatMemoryEstimate+Cluster.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon
import SwiftLMCore

private let log = AppLogger.logger(category: "ClusterMemoryEstimate")
private let signposter = AppLogger.signposter(category: "Performance")

extension ChatMemoryEstimate {
  public static func estimateCluster(
    model: ModelDescriptor, options: ClusterLoadOptions, contextLength: Int?
  ) throws -> Self {
    let interval = signposter.beginInterval("ClusterEstimate", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterEstimate", interval) }
    guard model.kind == .chat, model.capabilities == .textOnly,
      !model.path.lowercased().hasSuffix(".gguf")
    else { throw EstimationError.invalid("Select an MLX text checkpoint for the cluster.") }
    try ChatLoadOptions(cluster: options).validateCluster()
    let input = try JSONDecoder().decode(LayerPartitionRequest.self, from: options.plan)
    try checkTransport(options, peers: input.peers)
    let directory = URL(fileURLWithPath: model.path, isDirectory: true)
    let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let metadata = try PartitionArchitecture.validatedConfiguration(
      config, preserving: JSONValue.self)
    let target = try Model.read(metadata)
    try checkArchitecture(metadata, target: target)
    let length = try clusterContext(target, options: options, requested: contextLength)
    guard input.layerBytes.count == target.numHiddenLayers else {
      throw EstimationError.invalid("Use the inventory for this checkpoint's layer count.")
    }
    let inventory = try clusterInventory(directory: directory, configuration: metadata)
    let measured = try inventory.request(peers: input.peers)
    guard measured.layerBytes == input.layerBytes,
      measured.firstOverheadBytes == input.firstOverheadBytes,
      measured.lastOverheadBytes == input.lastOverheadBytes
    else { throw EstimationError.invalid("Regenerate the inventory for this checkpoint.") }
    let plan = try measured.plan()
    let placement = try Placement(plan: plan, options: options)
    return try placement.estimate(target: target, context: length)
  }

  private static func checkTransport(
    _ options: ClusterLoadOptions, peers: [LayerPartitionRequest.Peer]
  ) throws {
    guard !options.ring || peers.count > 1 else {
      throw EstimationError.invalid("Provide at least two local peers for TCP Ring.")
    }
    let selected = Set(options.ssh)
    guard selected.count == options.ssh.count, selected.isSubset(of: peers.map(\.id)) else {
      throw EstimationError.invalid("Select each SSH worker once from the inventory.")
    }
    if let path = options.sshConfig {
      let file = URL(fileURLWithPath: path)
      guard try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true,
        FileManager.default.isReadableFile(atPath: path)
      else { throw EstimationError.invalid("Select a readable SSH configuration file.") }
    }
    for peer in options.ssh {
      _ = try ClusterTransport.sshArguments(
        peer: peer, configuration: options.sshConfig, executable: options.sshExecutable)
    }
    _ = try ClusterTransport.modelPaths(options.peerModel, sshPeers: selected)
  }

  private struct Architecture: Decodable {
    struct Flag: Decodable {
      let enabled: Bool

      init(from decoder: Decoder) throws {
        enabled = try decoder.singleValueContainer().decode(Bool.self)
      }
    }

    let hiddenAct: String?
    let attentionBias: Flag?
    let mlpBias: Flag?
    let useSlidingWindow: Flag?
    let ropeTraditional: Flag?
    let ropeScaling: JSONValue?
    let ropeParameters: JSONValue?
    let textConfig: JSONValue?
    let ropeTheta: Float
    let rmsNormEps: Float
  }

  private static func checkArchitecture(_ metadata: Data, target: Model) throws {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let config = try decoder.decode(Architecture.self, from: metadata)
    let qwen = target.modelType == "qwen2"
    let attentionBias = config.attentionBias?.enabled ?? qwen
    guard config.textConfig == nil, config.hiddenAct == "silu" || (qwen && config.hiddenAct == nil),
      attentionBias == qwen, config.mlpBias?.enabled != true,
      config.useSlidingWindow?.enabled != true, config.ropeTraditional?.enabled != true,
      config.ropeScaling == nil, config.ropeParameters == nil,
      config.ropeTheta > 0, config.rmsNormEps > 0
    else {
      throw EstimationError.invalid("Use full attention with SiLU and unscaled RoPE.")
    }
  }

  private static func clusterContext(
    _ target: Model, options: ClusterLoadOptions, requested: Int?
  ) throws -> Int64 {
    guard PartitionArchitecture(rawValue: target.modelType) != nil,
      let maximum = target.maxPositionEmbeddings, maximum > 0, maximum <= Int32.max,
      target.numKeyValueHeads != nil, let intermediate = target.intermediateSize,
      intermediate <= Int32.max, target.vocabSize <= Int32.max, target.hiddenSize <= Int32.max,
      target.dimension.isMultiple(of: Limits.pair)
    else { throw EstimationError.invalid("Check the partition dimensions.") }
    if target.modelType != "qwen3" {
      guard target.hiddenSize.isMultiple(of: target.numAttentionHeads),
        target.headDim == nil || target.headDim == target.hiddenSize / target.numAttentionHeads
      else { throw EstimationError.invalid("Check the Llama or Qwen2 attention dimensions.") }
    }
    let length = requested ?? maximum
    guard length >= options.maxTokens, length <= maximum,
      options.stopToken.allSatisfy({ $0 < target.vocabSize })
    else {
      throw EstimationError.invalid("Check cluster output length, context and stop token IDs.")
    }
    return Int64(length)
  }

  private static func clusterInventory(directory: URL, configuration: Data) throws
    -> LlamaWeightInventory
  {
    var inventory = try LlamaWeightInventory(configuration: configuration)
    let files = try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil)
    for file in files
    where file.pathExtension == "safetensors"
      && file.lastPathComponent.hasPrefix("model")
    {
      let shard = try safetensorHeader(file)
      try inventory.add(header: shard.data, payloadBytes: shard.payloadBytes)
    }
    return inventory
  }

  static func safetensorHeader(_ file: URL) throws -> (data: Data, payloadBytes: UInt64) {
    try Task.checkCancellation()
    let handle = try FileHandle(forReadingFrom: file)
    defer {
      do {
        try handle.close()
      } catch {
        log.error("cluster.header_close_failed path=\(file.path, privacy: .public)")
      }
    }
    let prefixSize = LlamaWeightInventory.prefixSize
    guard let prefix = try handle.read(upToCount: prefixSize) else {
      throw EstimationError.invalid("Missing safetensors length in \(file.lastPathComponent).")
    }
    let length = try LlamaWeightInventory.headerLength(prefix)
    let end = try handle.seekToEnd()
    let start = UInt64(prefixSize + length)
    guard end >= start else { throw EstimationError.invalid("Truncated safetensors header.") }
    try handle.seek(toOffset: UInt64(prefixSize))
    guard let header = try handle.read(upToCount: length), header.count == length else {
      throw EstimationError.invalid("Incomplete safetensors header.")
    }
    return (header, end - start)
  }
}

// MARK: - ChatMemoryEstimate

extension ChatMemoryEstimate {
  private struct Placement {
    let workers: Int64
    let local: Int64
    let layers: Int64
    let weights: Int64
    let projectsLogits: Bool
    let options: ClusterLoadOptions

    init(plan: LayerPartitionRequest.Plan, options: ClusterLoadOptions) throws {
      let remote = Set(options.ssh)
      let ranks = plan.assignments.filter { !remote.contains($0.peer) }
      self.options = options
      workers = Int64(plan.assignments.count)
      local = Int64(ranks.count)
      layers = try ranks.reduce(0) { count, rank in
        try sum(count, Int64(rank.endLayerExclusive - rank.startLayer))
      }
      weights = try ranks.reduce(0) { try sum($0, $1.usedBytes) }
      projectsLogits = plan.assignments.last.map { !remote.contains($0.peer) } ?? false
    }

    func estimate(target: Model, context: Int64) throws -> ChatMemoryEstimate {
      let sessions = options.ring ? 1 : min(workers, Int64(options.maximumBatchSize))
      // Mixed weights can promote projections to FP32 despite a half-precision config.
      let bits = Int(Limits.floatBytes * Limits.bitsPerByte)
      let pair = try target.keyValuePair(bytes: Limits.floatBytes, bits: bits)
      // A resumed prompt grows from its exact prefix, adding whole blocks for the suffix.
      let rows =
        try context <= Limits.cacheStep ? Limits.cacheStep : sum(context, Limits.cacheStep - 1)
      let tensor = try product(rows, pair / Limits.pair)
      let padding = try options.cpu ? 0 : allocatorPadding([tensor], pageSize: Int64(getpagesize()))
      let perLayer = try product(Limits.pair, sum(tensor, padding))
      let retained = try product(layers, perLayer)
      let active = try product(sessions, retained)
      // Only one forward runs per rank. Growth can overlap the previous buffers for
      // the active sequence with a separate slice update on the current layer.
      let growth = try sum(context > Limits.cacheStep ? retained : 0, product(local, perLayer))
      let prefill = try workspace(target, length: context, context: context)
      let decode = try workspace(target, length: 1, context: context)
      let total = try sum(weights, active, retained, growth, max(prefill, decode))
      log.debug("cluster.memory_estimated bytes=\(total, privacy: .public)")
      return try ChatMemoryEstimate(
        modelBytes: weights,
        allocatorPaddingBytes: nil,
        outputCastBytes: nil,
        layerCastBytes: nil,
        draftBytes: 0,
        cacheBytes: active,
        draftCacheBytes: 0,
        promptSnapshotBytes: retained,
        historySnapshotBytes: nil,
        prefillBytes: sum(growth, prefill),
        decodeBytes: sum(growth, decode),
        totalBytes: total,
        parallel: Int(sessions),
        contextLength: Int(context),
        kvBits: bits,
        isLowerBound: false)
    }

    private func workspace(_ target: Model, length: Int64, context: Int64) throws -> Int64 {
      let transport = try protocolBytes(target, length: length)
      guard local > 0 else { return transport }
      let hidden = try product(target.hiddenSize, length, Limits.floatBytes)
      let keys = try product(target.heads, target.dimension, length, Limits.floatBytes)
      let queries = try product(
        target.numAttentionHeads, target.dimension, length, Limits.floatBytes)
      // Residual, normalized input and output use the model width. Qwen3 can use a
      // wider attention projection and the per-head norms add a query and key buffer.
      let vectors: Int64 = 3
      let normalized = try target.modelType == "qwen3" ? sum(queries, keys) : 0
      let projected = try sum(product(vectors, sum(hidden, queries, keys)), normalized)
      let attention = try sum(projected, scores(target, length: length, context: context))
      // The gate and up projections can overlap their product and the residual.
      let projections: Int64 = 3
      let feedForward = try sum(
        product(Limits.pair, hidden),
        product(projections, length, target.intermediateSize ?? 0, Limits.floatBytes))
      // Only the final rank projects the last hidden state onto the vocabulary.
      let logits =
        try projectsLogits ? product(target.vocabSize, Limits.floatBytes, Limits.pair) : 0
      return try sum(transport, product(local, max(attention, feedForward)), logits)
    }

    private func scores(_ target: Model, length: Int64, context: Int64) throws -> Int64 {
      // Metal fuses full causal attention for these widths. Short queries may still
      // use the unfused vector path. CPU materializes scores, probabilities and a mask.
      let vectorQueries: Int64 = 8
      let fused = !options.cpu && Limits.FusedHeadWidth(rawValue: target.dimension) != nil
      let rows = fused ? min(length, vectorQueries) : length
      let pair = try product(Limits.pair, target.numAttentionHeads, Limits.floatBytes)
      return try product(rows, context, sum(pair, 1))
    }

    private func protocolBytes(_ target: Model, length: Int64) throws -> Int64 {
      // The host and coordinator can each own a complete request or response line.
      let lines = try product(Limits.pair, Int64(ClusterLoadOptions.maximumLineBytes))
      let prompts = try product(local, length, Int64(MemoryLayout<Int32>.size))
      guard workers > 1 else { return try sum(lines, prompts) }
      let raw = try product(length, target.hiddenSize, Limits.floatBytes)
      if options.ring {
        // Each adjacent pair has a native sending and receiving buffer.
        return try sum(lines, prompts, product(workers - 1, Limits.pair, raw))
      }
      // The ordinary coordinator relays FP32 activation data in Base64 JSON.
      let inputGroup: Int64 = 3
      let outputGroup: Int64 = 4
      let encoded = try product(sum(raw, inputGroup - 1) / inputGroup, outputGroup)
      _ = try ClusterFrame.prefix(for: Int(sum(encoded, 1)))
      let frame = try sum(raw, product(Limits.pair, encoded))
      return try sum(lines, prompts, product(workers - 1, frame), product(local, frame))
    }
  }
}
