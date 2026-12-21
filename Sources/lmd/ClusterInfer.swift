//
//  ClusterInfer.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Darwin
import Foundation
import SwiftLMBackend
import SwiftLMMonitor
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterInfer")

struct ClusterInfer: AsyncParsableCommand {
  static let configuration = CommandConfiguration(
    commandName: "infer",
    abstract: "Generate Llama, Qwen2, dense Qwen3 or dense Qwen3.5 tokens across workers.",
    discussion: """
      All workers use the coordinator's checkpoint. A worker runs locally unless
      --ssh selects it. Each remote Mac needs lmd on its SSH PATH. Use a bias-free
      Llama or dense Qwen3 checkpoint, or a Qwen2 checkpoint with query, key and value biases.
      Dense Qwen3.5 workers use the text layers and retain recurrent prompt states.
      Use SiLU, default rotary embeddings and floating-point or MLX affine weights.

      The default single step returns nextToken and logits. Longer runs return
      greedy token IDs and omit stop tokens from generatedTokens. Timings separate
      startup, prompt and decode. Overhead includes encoding, transport and scheduling.
      Reserve memory for the attention cache, activations and the operating system.

      With --ring, at least two local workers exchange activation tensors over
      loopback TCP. Each rank reports send time and receive wait separately.
      Receive wait includes earlier ranks' work. Byte counts include precision headers.

      With --local-decode, peers process the prompt and predict the first token.
      If generation continues, a local worker restores their attention caches.
      The full model and cache must fit locally. Use one floating-point precision for weights and scales.

      With --measure-transport, each worker echoes three small and three 1 MiB
      frames before inference. The report gives median round-trip times in ms
      and payload throughput in Mbps. Prompt and decode totals separate JSON
      encoding and decoding at both ends from worker compute and transfer time.
      With --ring, the echo probes measure the coordinator channel. Inspect
      ringPrompt and ringDecode for activation transfers between ranks.

      Example
      lmd cluster infer peers.json --model /Models/TinyLlama --max-tokens 16 --ssh studio 1 42
      """
  )

  @Argument(help: "Read the JSON input for cluster plan.")
  var input: String

  @Option(help: "Use this checkpoint on the coordinator and by default on each worker.")
  var model: String

  @Option(help: "Run this peer over SSH. Repeat for each remote peer. Use its SSH host as its ID.")
  var ssh: [String] = []

  @Option(help: "Use this SSH configuration file for all peers selected with --ssh.")
  var sshConfig: String?

  @Option(name: .customLong("ssh-executable"), help: "Use this absolute lmd path on SSH peers.")
  var sshExecutable: String?

  @Flag(help: "Keep workers open. Read a JSON array of token sequences per input line.")
  var batch = false

  @Flag(name: .customLong("cluster-host"), help: .hidden)
  var clusterHost = false

  @Option(name: .customLong("cluster-context-length"), help: .hidden)
  var clusterContextLength: Int?

  @Option(help: "Set a different checkpoint path for an SSH peer. Repeat host=/path for each peer.")
  var peerModel: [String] = []

  @Flag(help: "Run MLX on the CPU on every peer.")
  var cpu = false

  @Flag(help: "Exchange activations over MLX TCP Ring between local workers.")
  var ring = false

  @Flag(help: "Transfer the prompt cache and decode subsequent tokens on this Mac.")
  var localDecode = false

  @Option(help: "Cap available local bytes for weights, attention cache and restore buffers.")
  var localDecodeBytes: Int64?

  @Flag(help: "Measure each worker channel for a future --rebalance-from run.")
  var measureTransport = false

  @Option(help: "Limit the number of generated tokens.")
  var maxTokens = 1

  @Option(help: "Also stop on this token ID. Repeat to specify more IDs.")
  var stopToken: [Int32] = []

  @Option(help: "Balance worker times using an infer result or a file of batch results.")
  var rebalanceFrom: String?

  @Argument(help: "Provide the prompt as integer token IDs.")
  var tokens: [Int32] = []

  struct Result: Encodable {
    let nextToken: Int32?
    let logits: [Float]?
    let generatedTokens: [Int32]
    let stopToken: Int32?
    let finishReason: String
    let timings: [ClusterTiming]
    let localDecodeTiming: ClusterTiming?
    let transferredCacheBytes: Int64?
    let cacheTransferMS: Double?
    var cachedTokens: Int?
    var rebalance: ClusterRebalance?
  }

  func run() async throws {
    let pool = ClusterWorkerPool(persistent: batch)
    let interrupts = [SIGINT, SIGTERM].map { number in
      // Workers must accept Process.terminate(). A child inherits SIG_IGN, but exec
      // restores the default action for a signal with a handler.
      let previous =
        number == SIGINT
        ? signal(number, SIG_IGN)
        : signal(number) { _ in
          // The dispatch source cancels the pool outside the signal handler.
        }
      let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
      source.setEventHandler { pool.cancel(signal: number) }
      source.activate()
      return (source, previous)
    }
    defer {
      for (source, previous) in interrupts {
        source.cancel()
        signal(Int32(source.handle), previous)
      }
    }
    do {
      try await withTaskCancellationHandler {
        try generate(using: pool)
      } onCancel: {
        pool.cancel()
      }
    } catch is CancellationError {
      let signalExitBase: Int32 = 128
      throw ExitCode(signalExitBase + (pool.cancellationSignal ?? SIGINT))
    }
  }

  private func generate(using pool: ClusterWorkerPool) throws {
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ClusterInfer", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterInfer", interval) }
    let plan = try selectedPlan()
    let result: Result?
    do {
      if ring {
        guard ssh.isEmpty else {
          throw ValidationError("Use --ring with local peers.")
        }
        result = try ClusterRing.withHostfile(size: plan.assignments.count) { hostfile in
          try execute(plan, using: pool, hostfile: hostfile)
        }
      } else {
        result = try execute(plan, using: pool, hostfile: nil)
      }
    } catch {
      // Cancelling a blocked read can report EOF before the next cancellation check.
      let interrupted = pool.cancellationSignal != nil
      let failed = pool.cancelled && !interrupted
      pool.cancel()
      pool.waitForExit()
      if interrupted { throw CancellationError() }
      if failed { throw ValidationError("A worker exited during cluster inference.") }
      throw error
    }
    try pool.close()
    if let result { try write(result, pool: pool) }
    log.notice("cluster.inference_finished")
  }

  func write(_ result: some Encodable, pool: ClusterWorkerPool) throws {
    var output = try JSONEncoder().encode(result)
    output.append(contentsOf: "\n".utf8)
    try ClusterBatchOutput.write(output, pool: pool)
  }

  private func selectedPlan() throws -> LayerPartitionRequest.Plan {
    guard maxTokens > 0 else { throw ValidationError("Provide a positive --max-tokens.") }
    guard !clusterHost || batch, clusterContextLength == nil || clusterHost else {
      throw ValidationError("The model host requires batch input.")
    }
    guard batch == tokens.isEmpty, !batch || !localDecode else {
      throw ValidationError("Provide prompt IDs or use --batch without --local-decode.")
    }
    if sshExecutable != nil, ssh.isEmpty {
      throw ValidationError("Select an SSH peer with --ssh before setting --ssh-executable.")
    }
    if localDecode, maxTokens <= 1 {
      throw ValidationError("Use --max-tokens 2 or higher with --local-decode.")
    }
    if let localDecodeBytes, !localDecode || localDecodeBytes <= 0 {
      throw ValidationError("--local-decode-bytes requires --local-decode and a positive budget.")
    }
    let data = try Data(contentsOf: URL(fileURLWithPath: input))
    let request = try JSONDecoder().decode(LayerPartitionRequest.self, from: data)
    guard let rebalanceFrom else { return try request.plan() }
    let previous = try Data(contentsOf: URL(fileURLWithPath: rebalanceFrom), options: .mappedIfSafe)
    return try request.rebalanced(using: previous, ring: ring, sshPeers: Set(ssh))
  }

  private func remoteArguments(for plan: LayerPartitionRequest.Plan) throws -> [String: [String]] {
    if let sshConfig {
      guard !ssh.isEmpty else { throw ValidationError("--ssh-config requires --ssh.") }
      let values = try URL(fileURLWithPath: sshConfig).resourceValues(forKeys: [.isRegularFileKey])
      guard values.isRegularFile == true, FileManager.default.isReadableFile(atPath: sshConfig)
      else {
        throw ValidationError("Provide a readable --ssh-config file.")
      }
    }
    let peers = Set(plan.assignments.map(\.peer))
    var arguments: [String: [String]] = [:]
    for host in ssh {
      guard peers.contains(host) else { throw ValidationError("Unknown SSH peer \(host).") }
      arguments[host] = try ClusterTransport.sshArguments(
        peer: host, configuration: sshConfig, executable: sshExecutable)
    }
    return arguments
  }

  private func execute(
    _ plan: LayerPartitionRequest.Plan, using pool: ClusterWorkerPool, hostfile: URL?
  ) throws -> Result? {
    guard let last = plan.assignments.last else { throw ValidationError("Provide a peer.") }
    var peers: [Peer] = []
    let commands = try remoteArguments(for: plan)
    let paths = try ClusterTransport.modelPaths(peerModel, sshPeers: Set(commands.keys))
    let sessionVersion = batch ? ClusterWorker.currentSessionVersion : nil
    var modelInfo: ClusterWorker.Ready?
    for (index, assignment) in plan.assignments.enumerated() {
      let partition = LlamaPartition(
        layers: assignment.startLayer..<assignment.endLayerExclusive,
        layerCount: last.endLayerExclusive,
        availableBytes: assignment.availableBytes
      )
      let start = ContinuousClock.now
      let arguments = commands[assignment.peer]
      let channel = try pool.start(
        peer: assignment.peer, sshArguments: arguments, hostfile: hostfile, rank: index)
      let version = measureTransport ? ClusterWorker.transportVersion : nil
      try channel.send(
        ClusterWorker.Request(
          model: paths[assignment.peer] ?? model,
          cpu: cpu,
          partition: partition,
          transportVersion: version,
          transfer: localDecode ? .init(promptLength: tokens.count, decodeSteps: nil) : nil,
          ring: ring ? .init(index: index, size: plan.assignments.count) : nil,
          sessionVersion: sessionVersion
        ))
      guard let ready = try channel.receive(ClusterWorker.Ready.self) else {
        throw ValidationError("Worker \(assignment.peer) exited during setup.")
      }
      guard ready.sessionVersion == sessionVersion, ready.transportVersion == version,
        (ready.cache != nil) == localDecode
      else {
        throw ValidationError("Worker \(assignment.peer) does not support the requested protocol.")
      }
      if let modelInfo, ready != modelInfo {
        throw ValidationError("Use the same model and generation settings on every peer.")
      }
      modelInfo = ready
      let setup = (ContinuousClock.now - start) / .milliseconds(1)
      let link =
        measureTransport ? try channel.measure(path: arguments == nil ? .local : .ssh) : nil
      var timing = ClusterTiming(assignment: assignment, setupMS: setup, transport: link)
      timing.workerPath = arguments == nil ? .local : .ssh
      peers.append(Peer(channel: channel, timing: timing))
    }
    guard let modelInfo else { throw ValidationError("At least one worker must start.") }
    try ClusterCheckpoint.verify(
      worker: modelInfo.checkpoint, hasLocalWorker: commands.count < plan.assignments.count
    ) {
      try ClusterWorker.Checkpoint(model: model).digest
    }
    if ring { try connectRing(&peers, pool: pool) }
    if batch {
      try runBatches(peers: peers, info: modelInfo, pool: pool, rebalance: plan.rebalance)
      return nil
    }
    var result = try decode(peers: peers, info: modelInfo, pool: pool)
    result.rebalance = plan.rebalance
    return result
  }

}

// MARK: - ClusterInfer

extension ClusterInfer {
  private func connectRing(_ peers: inout [Peer], pool: ClusterWorkerPool) throws {
    // Each MLX rank waits for its neighbors. Start every rank before reading replies.
    for peer in peers { try peer.channel.send(true) }
    let timeout = DispatchWorkItem { pool.stopUnconnectedRing() }
    let timeoutSeconds = 30
    DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(timeoutSeconds), execute: timeout)
    defer { timeout.cancel() }
    for index in peers.indices {
      guard let elapsed = try peers[index].channel.receive(Double.self) else {
        throw ValidationError("TCP Ring rank \(index) disconnected during setup.")
      }
      peers[index].timing.ringSetupMS = elapsed
    }
  }

  private typealias RingRead = @Sendable () throws -> (ClusterTiming, LlamaPartition.Payload?)

  func evaluateRing(
    _ peers: inout [Peer], generation: ClusterGeneration, command: ClusterWorker.Command? = nil
  ) throws -> LlamaPartition.Payload {
    let prompt = generation.generatedTokens.isEmpty
    // Start every rank before waiting for a neighbor to send its activation.
    let reads: [RingRead] = try peers.enumerated().map { index, peer in
      let step = ClusterRingLink.Step(
        position: generation.position,
        length: generation.input.count,
        tokens: index == 0 ? generation.input : nil,
        returnLogits: !clusterHost && maxTokens == 1)
      let start = ContinuousClock.now
      let sent = try peer.channel.sendStep(step, command: command)
      return { try Self.readRing(peer, start: start, sent: sent, prompt: prompt) }
    }
    var prediction: LlamaPartition.Payload?
    try ClusterPipeline.exchange(reads) { index, result in
      peers[index].timing = result.0
      if index == peers.count - 1 {
        prediction = result.1
      } else if result.1 != nil {
        throw ValidationError("Only the final rank can return a prediction.")
      }
    }
    guard let prediction else {
      throw ValidationError("The final TCP Ring rank did not return a prediction.")
    }
    return prediction
  }

  private static func readRing(
    _ peer: Peer, start: ContinuousClock.Instant, sent: ClusterChannel.Coding, prompt: Bool
  ) throws -> (ClusterTiming, LlamaPartition.Payload?) {
    guard let (reply, coding) = try peer.channel.receiveTimed(ClusterRingLink.Reply.self) else {
      throw ValidationError("TCP Ring worker \(peer.timing.peer) disconnected during inference.")
    }
    let elapsed = (ContinuousClock.now - start) / .milliseconds(1)
    var timing = peer.timing
    let transfer = try timing.transport.map { _ in
      try peer.channel.transfer(sent: sent, received: coding)
    }
    timing.recordRing(
      prompt: prompt,
      computeMS: reply.computeMS,
      sendMS: reply.sendMS,
      sentBytes: reply.sentBytes,
      receiveWaitMS: reply.receiveWaitMS,
      receivedBytes: reply.receivedBytes,
      control: transfer.map { ($0, elapsed) })
    return (timing, reply.output)
  }

  private struct LocalDecoder {
    var peer: Peer
    let bytes: Int64
    let transferMS: Double
  }

  private func restore(
    peers: [Peer], info: ClusterWorker.Ready, pool: ClusterWorkerPool
  ) throws -> LocalDecoder {
    guard let layout = info.cache, layout.offset == tokens.count,
      layout.layerCount == peers.last?.timing.endLayerExclusive
    else { throw ValidationError("Missing or invalid prompt cache layout.") }
    let total = try layout.totalBytes
    let available = AvailableMemory.read().availableBytes
    let budget = min(available, localDecodeBytes ?? available)
    if layout.hasRecurrentLayers {
      let positions = layout.offset + min(info.contextLength - layout.offset, maxTokens - 1)
      let cache = try layout.restoreBytes(positions: positions) { size in
        try ChatMemoryEstimate.clusterBufferBytes(size, cpu: cpu)
      }
      let directory = URL(fileURLWithPath: model, isDirectory: true)
      let required = try ChatMemoryEstimate.localDecodeBytes(
        directory: directory, cpu: cpu, cacheBytes: cache)
      guard required <= budget else {
        throw ValidationError("Local decode needs \(required) bytes. The budget is \(budget).")
      }
    }
    let layers = 0..<layout.layerCount
    let partition = LlamaPartition(
      layers: layers, layerCount: layout.layerCount, availableBytes: budget)
    let start = ContinuousClock.now
    let channel = try pool.start(peer: "local-decode")
    try channel.send(
      ClusterWorker.Request(
        model: model,
        cpu: cpu,
        partition: partition,
        transportVersion: info.transportVersion,
        transfer: .init(promptLength: tokens.count, decodeSteps: maxTokens - 1)
      ))
    guard let ready = try channel.receive(ClusterWorker.Ready.self), ready == info else {
      throw ValidationError("Check the full local checkpoint, cache layout and decode budget.")
    }
    let setup = (ContinuousClock.now - start) / .milliseconds(1)
    let transport = measureTransport ? try channel.measure(path: .local) : nil
    var timing = ClusterTiming(
      peer: "local-decode", layers: layers, setupMS: setup, transport: transport)
    timing.workerPath = .local
    let transfer = ContinuousClock.now
    for peer in peers {
      let range = peer.timing.startLayer..<peer.timing.endLayerExclusive
      try peer.channel.relayCache(layout, layers: range, to: channel)
    }
    guard try channel.receive(Bool.self) == true else {
      throw ValidationError("The local worker did not restore all prompt layers.")
    }
    let elapsed = (ContinuousClock.now - transfer) / .milliseconds(1)
    return LocalDecoder(
      peer: Peer(channel: channel, timing: timing), bytes: total, transferMS: elapsed)
  }

  private func decode(
    peers: [Peer], info: ClusterWorker.Ready, pool: ClusterWorkerPool
  ) throws -> Result {
    var peers = peers
    var generation = try ClusterGeneration(
      prompt: tokens,
      maximum: maxTokens,
      contextLength: info.contextLength,
      vocabularySize: info.vocabularySize,
      stopTokens: info.stopTokens.union(stopToken)
    )
    var logits: [Float]?
    var next: Int32?
    var local: LocalDecoder?
    while !generation.input.isEmpty {
      try Task.checkCancellation()
      var payload = LlamaPartition.Payload.tokens(generation.input)
      if localDecode, generation.position > 0 {
        if local == nil { local = try restore(peers: peers, info: info, pool: pool) }
        let step = ClusterWorker.Step(
          input: payload, position: generation.position, returnLogits: false)
        guard let result = try local?.peer.evaluate(step) else {
          throw ValidationError("Missing local decode worker.")
        }
        payload = result
      } else if ring {
        payload = try evaluateRing(&peers, generation: generation)
      } else {
        for index in peers.indices {
          let step = ClusterWorker.Step(
            input: payload, position: generation.position, returnLogits: maxTokens == 1)
          payload = try peers[index].evaluate(step)
        }
      }
      switch payload {
      case .logits(let scores) where maxTokens == 1:
        logits = scores
        next = try ClusterWorker.bestToken(scores)
        guard let next else { throw ValidationError("Missing next token.") }
        try generation.accept(next)
      case .tokens(let ids) where ids.count == 1:
        try generation.accept(ids[0])
      default:
        throw ValidationError("Unexpected response from the final worker.")
      }
    }
    return Result(
      nextToken: next,
      logits: logits,
      generatedTokens: generation.generatedTokens,
      stopToken: generation.stopToken,
      finishReason: generation.stopToken == nil ? "length" : "stop",
      timings: peers.map(\.timing),
      localDecodeTiming: local?.peer.timing,
      transferredCacheBytes: local?.bytes,
      cacheTransferMS: local?.transferMS
    )
  }
}
