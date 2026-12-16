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
    guard model.kind == .chat, model.capabilities.text,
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
    guard model.capabilities == .textOnly || target.isQwen35 else {
      throw EstimationError.invalid("Select an MLX text checkpoint for the cluster.")
    }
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
    let placement = try Placement(plan: plan, options: options, target: target)
    return try placement.estimate(target: target, context: length, inventory: inventory)
  }

  /// Read only the headers. One local worker owns all text layers and one tied embedding.
  public static func localDecodeBytes(directory: URL, cpu: Bool, cacheBytes: Int64) throws -> Int64
  {
    guard cacheBytes > 0 else {
      throw EstimationError.invalid("Provide a positive cache and restore buffer size.")
    }
    let interval = signposter.beginInterval("LocalDecodeEstimate", id: signposter.makeSignpostID())
    defer { signposter.endInterval("LocalDecodeEstimate", interval) }
    let config = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    let inventory = try clusterInventory(directory: directory, configuration: config)
    let request = try inventory.request(peers: [.init(id: "local-decode", availableBytes: .max)])
    let layers = try request.layerBytes.reduce(0) { try sum($0, $1) }
    let weights = try sum(request.firstOverheadBytes, layers, request.lastOverheadBytes)
    var loading = ClusterLoading()
    try loading.addRank(inventory.qwenTensorSizes(), weightBytes: weights, cpu: cpu)
    return try sum(weights, loading.padding ?? 0, max(cacheBytes, loading.projectionCopies))
  }

  public static func clusterBufferBytes(_ bytes: Int64, cpu: Bool) throws -> Int64 {
    guard bytes >= 0 else { throw EstimationError.invalid("Use a nonnegative buffer size.") }
    guard !cpu else { return bytes }
    return try sum(bytes, allocatorPadding([bytes], pageSize: Int64(getpagesize())))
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
      throw EstimationError.invalid("Use SiLU and default rotary embeddings for cluster inference.")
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
    if target.modelType != "qwen3", !target.isQwen35 {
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
  private struct ClusterRank {
    let assignment: LayerPartitionRequest.Assignment
    let attention: Int64
    let recurrent: Int64

    init(_ assignment: LayerPartitionRequest.Assignment, schedule: [String]?) {
      self.assignment = assignment
      let range = assignment.startLayer..<assignment.endLayerExclusive
      recurrent = Int64(schedule?[range].count { $0 == "linear_attention" } ?? 0)
      attention = Int64(range.count) - recurrent
    }

    func select(_ sizes: [String: Int64], model: Model) -> [String: Int64] {
      let first = assignment.startLayer == 0
      let last = assignment.endLayerExclusive == model.numHiddenLayers
      let tied = model.tieWordEmbeddings == .bool(true)
      let range = assignment.startLayer..<assignment.endLayerExclusive
      return sizes.filter { name, _ in
        if name.hasPrefix("model.embed_tokens.") { return first || (last && tied) }
        if name.hasPrefix("model.norm.") { return last }
        if name.hasPrefix("lm_head.") { return last && !tied }
        guard name.hasPrefix("model.layers."),
          let layer = name.dropFirst("model.layers.".count).split(separator: ".").first,
          let index = Int(layer)
        else { return false }
        return range.contains(index)
      }
    }
  }

  struct ClusterLoading {
    private(set) var padding: Int64?
    private(set) var projectionCopies: Int64 = 0

    mutating func addRank(_ sizes: [String: Int64], weightBytes: Int64, cpu: Bool) throws {
      let page = Int64(getpagesize())
      if !cpu {
        let bytes = try qwenWeightBytes(sizes, pageSize: page)
        padding = try sum(padding ?? 0, max(0, bytes - weightBytes))
      }
      // Each worker keeps its original weights until it finishes preparing all layers.
      var sources: [Int64] = []
      let suffix = "linear_attn.in_proj_qkv.scales"
      for key in sizes.keys where key.hasSuffix(suffix) {
        let prefix = String(key.dropLast(suffix.count)) + "linear_attn.in_proj_"
        let names = ["qkv", "z", "b", "a"].map { prefix + $0 }
        guard names.allSatisfy({ sizes[$0 + ".scales"] != nil }) else { continue }
        for name in names {
          sources += [".weight", ".scales", ".biases"].compactMap { sizes[name + $0] }
        }
      }
      let extra = try cpu ? 0 : allocatorPadding(sources, pageSize: page)
      let bytes = try sources.reduce(extra) { try sum($0, $1) }
      // The coordinator waits for each worker to finish setup before starting the next.
      projectionCopies = max(projectionCopies, bytes)
    }
  }

  // Metal retains inputs to pending commands until completion. Each earlier layer can
  // still own its attention inputs and the gate and up projections of its feed-forward block.
  static func queuedClusterProjections(
    _ target: Model, length: Int64, earlier: ArraySlice<String>
  ) throws -> Int64 {
    guard !earlier.isEmpty else { return 0 }
    let bytes = try target.unknownPrecision ? Limits.floatBytes : target.elementBytes()
    let layout = try target.cacheLayout(bytes: bytes)
    let recurrent = Int64(earlier.count { $0 == "linear_attention" })
    let attention = Int64(earlier.count) - recurrent
    let heads = try sum(target.numAttentionHeads, target.heads)
    let full = try product(Limits.pair, heads, target.dimension)
    let feed = try product(Limits.pair, target.intermediateSize ?? 0)
    let width = try sum(
      product(recurrent, layout.linearWidth),
      product(attention, full),
      product(Int64(earlier.count), feed))
    return try product(length, bytes, width)
  }

  private struct ClusterCache {
    let active: Int64
    let retained: Int64
    let growth: Int64
  }

  private struct Placement {
    let workers: Int64
    let ranks: [ClusterRank]
    let weights: Int64
    let projectsLogits: Bool
    let options: ClusterLoadOptions
    var local: Int64 { Int64(ranks.count) }
    var sessions: Int64 {
      let limit = ClusterLoadOptions.sessionLimit(ranks: Int(workers), ring: options.ring)
      return Int64(min(limit, options.maximumBatchSize))
    }
    var retainedPrompts: Int64 { Int64(ClusterLoadOptions.retainedPromptCount) }

    init(plan: LayerPartitionRequest.Plan, options: ClusterLoadOptions, target: Model) throws {
      let remote = Set(options.ssh)
      let schedule = target.isQwen35 ? target.layerTypes : nil
      if target.isQwen35, schedule?.count != Int(target.numHiddenLayers) {
        throw EstimationError.invalid("Provide an attention schedule for every Qwen3.5 layer.")
      }
      self.options = options
      workers = Int64(plan.assignments.count)
      ranks = plan.assignments.filter { !remote.contains($0.peer) }
        .map { ClusterRank($0, schedule: schedule) }
      weights = try ranks.reduce(0) { try sum($0, $1.assignment.usedBytes) }
      projectsLogits = plan.assignments.last.map { !remote.contains($0.peer) } ?? false
    }

    func estimate(target: Model, context: Int64, inventory: LlamaWeightInventory) throws
      -> ChatMemoryEstimate
    {
      // Mixed weights can promote projections to FP32 despite a half-precision config.
      let bits = Int(Limits.floatBytes * Limits.bitsPerByte)
      let cache = try cacheBytes(target, context: context, bits: bits)
      let prefill = try workspace(target, length: context, context: context)
      let decode = try workspace(target, length: 1, context: context)
      var loading = ClusterLoading()
      if target.isQwen35, !ranks.isEmpty {
        let sizes = try inventory.qwenTensorSizes()
        for rank in ranks {
          try loading.addRank(
            rank.select(sizes, model: target),
            weightBytes: rank.assignment.usedBytes,
            cpu: options.cpu)
        }
      }
      let inference = try sum(cache.active, cache.retained, cache.growth, max(prefill, decode))
      let overhead = try workerOverhead()
      let total = try sum(
        weights, loading.padding ?? 0, overhead, max(inference, loading.projectionCopies))
      log.debug("cluster.memory_estimated bytes=\(total, privacy: .public)")
      return try ChatMemoryEstimate(
        modelBytes: weights,
        allocatorPaddingBytes: loading.padding,
        outputCastBytes: nil,
        layerCastBytes: nil,
        draftBytes: 0,
        cacheBytes: cache.active,
        draftCacheBytes: 0,
        promptSnapshotBytes: cache.retained,
        historySnapshotBytes: nil,
        prefillBytes: sum(cache.growth, prefill),
        decodeBytes: sum(cache.growth, decode),
        totalBytes: total,
        parallel: Int(sessions),
        contextLength: Int(context),
        kvBits: bits,
        isLowerBound: false,
        clusterOverheadBytes: overhead)
    }

    private func workerOverhead() throws -> Int64 {
      // Small-model footprint samples on the M5 Max include the runtime and Metal libraries.
      let cpuMiB: Int64 = 16
      let metalMiB: Int64 = 160
      let runtimeMiB = options.cpu ? cpuMiB : metalMiB
      // MLX Ring allocates two 8 MiB collective buffers in each direction per rank.
      let collectiveMiB: Int64 = 32
      let bytesPerMiB: Int64 = 1_048_576
      return try product(local, runtimeMiB + (options.ring ? collectiveMiB : 0), bytesPerMiB)
    }

    private func cacheBytes(_ target: Model, context: Int64, bits: Int) throws
      -> ClusterCache
    {
      let attention = ranks.reduce(0) { $0 + $1.attention }
      let recurrent = ranks.reduce(0) { $0 + $1.recurrent }
      let kv = try attention > 0 ? attentionBytes(target, context: context, bits: bits) : 0
      let history = try product(kv, attention)
      let state = try recurrent > 0 ? product(recurrent, stateBytes(target)) : 0
      // GDN snapshots cover both sides of the final prompt token. Decoding updates
      // a third state. Attention layers can use the same K/V prefix at either boundary.
      let snapshots = try sum(history, product(Limits.pair, state))
      let active = try product(sessions, sum(snapshots, state))
      // Only ranks with attention can grow their cache during a forward pass.
      let updating = Int64(ranks.count { $0.attention > 0 })
      let growth = try sum(context > Limits.cacheStep ? history : 0, product(updating, kv))
      let retained = try product(retainedPrompts, snapshots)
      return ClusterCache(active: active, retained: retained, growth: growth)
    }

    private func attentionBytes(_ target: Model, context: Int64, bits: Int) throws -> Int64 {
      let pair = try target.keyValuePair(bytes: Limits.floatBytes, bits: bits)
      // A resumed prompt grows from its exact prefix, adding whole blocks for the suffix.
      let rows =
        try context <= Limits.cacheStep ? Limits.cacheStep : sum(context, Limits.cacheStep - 1)
      let tensor = try product(rows, pair / Limits.pair)
      return try product(Limits.pair, clusterBufferBytes(tensor, cpu: options.cpu))
    }

    private func stateBytes(_ target: Model) throws -> Int64 {
      let layout = try target.cacheLayout(bytes: Limits.floatBytes)
      guard let heads = target.linearNumValueHeads, let key = target.linearKeyHeadDim,
        let value = target.linearValueHeadDim, target.numHiddenLayers > layout.attention
      else { throw EstimationError.invalid("Check the Qwen3.5 recurrent state dimensions.") }
      let bytes = layout.fixed / (target.numHiddenLayers - layout.attention)
      guard !options.cpu else { return bytes }
      // The convolution history and recurrent matrix occupy separate Metal buffers.
      let matrix = try product(heads, key, value, Limits.floatBytes)
      let sizes = [matrix, bytes - matrix]
      return try sum(bytes, allocatorPadding(sizes, pageSize: Int64(getpagesize())))
    }

    private func workspace(_ target: Model, length: Int64, context: Int64) throws -> Int64 {
      let transport = try protocolBytes(target, length: length, context: context)
      guard local > 0 else { return transport }
      let hidden = try product(target.hiddenSize, length, Limits.floatBytes)
      var attention: Int64 = 0
      var recurrent: Int64 = 0
      if ranks.contains(where: { $0.attention > 0 }) {
        attention = try attentionWork(target, length: length, context: context, hidden: hidden)
      }
      if ranks.contains(where: { $0.recurrent > 0 }) {
        recurrent = try recurrentWork(target, length: length, hidden: hidden)
      }
      // The gate and up projections can overlap their product and the residual.
      let projections: Int64 = 3
      let feedForward = try sum(
        product(Limits.pair, hidden),
        product(projections, length, target.intermediateSize ?? 0, Limits.floatBytes))
      // Only the final rank projects the last hidden state onto the vocabulary.
      let logits =
        try projectsLogits ? product(target.vocabSize, Limits.floatBytes, Limits.pair) : 0
      return try ranks.reduce(sum(transport, logits)) { total, rank in
        let peak = max(
          feedForward, rank.attention > 0 ? attention : 0, rank.recurrent > 0 ? recurrent : 0)
        guard !options.cpu, target.isQwen35, let schedule = target.layerTypes else {
          return try sum(total, peak)
        }
        let end = rank.assignment.endLayerExclusive - 1
        let earlier = schedule[rank.assignment.startLayer..<end]
        let pending = try queuedClusterProjections(target, length: length, earlier: earlier)
        return try sum(total, peak, pending)
      }
    }

    private func attentionWork(_ target: Model, length: Int64, context: Int64, hidden: Int64) throws
      -> Int64
    {
      let keys = try product(target.heads, target.dimension, length, Limits.floatBytes)
      let queries = try product(
        target.numAttentionHeads, target.dimension, length, Limits.floatBytes)
      // Qwen normalizes Q and K. Qwen3.5 also projects a gate alongside Q.
      let vectors: Int64 = 3
      let normalized = try target.modelType == "qwen3" || target.isQwen35 ? sum(queries, keys) : 0
      let gate = try target.isQwen35 ? product(Limits.pair, queries) : 0
      let projected = try sum(product(vectors, sum(hidden, queries, keys)), normalized, gate)
      return try sum(projected, scores(target, length: length, context: context))
    }

    private func recurrentWork(_ target: Model, length: Int64, hidden: Int64) throws -> Int64 {
      let layout = try target.cacheLayout(bytes: Limits.floatBytes)
      guard let heads = target.linearNumValueHeads, let key = target.linearKeyHeadDim,
        let value = target.linearValueHeadDim
      else { throw EstimationError.invalid("Check the gated delta projections.") }
      let rows = try product(length, Limits.floatBytes)
      let projected = try product(rows, layout.linearWidth)
      // The convolution input and output overlap the normalized Q/K and gated values.
      let repeated = try product(rows, heads, sum(product(Limits.pair, key), value))
      let vectors = try product(Limits.pair, sum(hidden, projected, repeated))
      // The ops implementation can allocate a decayed state and an update before adding them.
      return try sum(vectors, product(Limits.pair, stateBytes(target)))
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

    private func protocolBytes(_ target: Model, length: Int64, context: Int64) throws -> Int64 {
      // The host and coordinator can each own a complete request or response line.
      let lines = try product(Limits.pair, Int64(ClusterLoadOptions.maximumLineBytes))
      // Every local rank needs the original prompt IDs through decode and prefix lookup.
      let prompts = try product(
        local, context, sum(sessions, retainedPrompts), Int64(MemoryLayout<Int32>.stride))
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
