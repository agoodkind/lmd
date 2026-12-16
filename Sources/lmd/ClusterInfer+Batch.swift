//
//  ClusterInfer+Batch.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMBackend
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterBatch")

extension ClusterInfer {
  struct Peer: Sendable {
    let channel: ClusterChannel
    var timing: ClusterTiming

    mutating func evaluate(_ step: ClusterWorker.Step) throws -> LlamaPartition.Payload {
      let start = ContinuousClock.now
      let sent = try channel.send(step)
      return try receive(start: start, sent: sent, prompt: step.position == 0)
    }

    mutating func receive(
      start: ContinuousClock.Instant, sent: ClusterChannel.Coding, prompt: Bool
    ) throws -> LlamaPartition.Payload {
      guard let (reply, received) = try channel.receiveTimed(ClusterWorker.Reply.self) else {
        throw ValidationError("Worker \(timing.peer) exited before returning the next result.")
      }
      let elapsed = (ContinuousClock.now - start) / .milliseconds(1)
      var transfer: ClusterTransport.Transfer?
      if timing.transport != nil {
        transfer = try channel.transfer(sent: sent, received: received)
      }
      timing.record(
        prompt: prompt,
        elapsedMS: elapsed,
        computeMS: reply.computeMS,
        transfer: transfer
      )
      return reply.output
    }
  }

  private final class Request {
    let id: Int
    let prefix: Int
    let singleStep: Bool
    var generation: ClusterGeneration
    var peers: [Peer]
    var payload: LlamaPartition.Payload
    var scores: [Float]?
    var next: Int32?

    var prefill: Bool { generation.generatedTokens.isEmpty }
    var finished: Bool { generation.input.isEmpty }

    init(id: Int, prefix: Int, generation: ClusterGeneration, peers: [Peer], singleStep: Bool) {
      self.id = id
      self.prefix = prefix
      self.generation = generation
      self.peers = peers
      self.singleStep = singleStep
      payload = .tokens(generation.input)
    }

    func accept(_ value: LlamaPartition.Payload) throws {
      switch value {
      case .logits(let logits) where singleStep:
        let token = try ClusterWorker.bestToken(logits)
        next = token
        scores = logits
        try generation.accept(token)
      case .tokens(let ids) where !singleStep && ids.count == 1:
        try generation.accept(ids[0])
      default:
        throw ValidationError("The last worker must return one prediction.")
      }
      payload = .tokens(generation.input)
    }

    func finish() throws -> Result {
      for peer in peers {
        try peer.channel.send(ClusterWorker.Command.finish(id: id, retain: true))
        guard try peer.channel.receive(Bool.self) == true else {
          throw ValidationError("Worker \(peer.timing.peer) did not finish request \(id).")
        }
      }
      return Result(
        nextToken: next,
        logits: scores,
        generatedTokens: generation.generatedTokens,
        stopToken: generation.stopToken,
        finishReason: generation.stopToken == nil ? "length" : "stop",
        timings: peers.map(\.timing),
        localDecodeTiming: nil,
        transferredCacheBytes: nil,
        cacheTransferMS: nil,
        cachedTokens: prefix)
    }
  }

  private typealias Exchange = @Sendable () throws -> (peer: Peer, payload: LlamaPartition.Payload)

  func runBatches(
    peers: [Peer], info: ClusterWorker.Ready, pool: ClusterWorkerPool, rebalance: ClusterRebalance?
  ) throws {
    let context = clusterContextLength ?? info.contextLength
    guard (1...info.contextLength).contains(context),
      stopToken.allSatisfy({ $0 >= 0 && $0 < info.vocabularySize })
    else { throw ValidationError("Check the cluster context and stop IDs.") }
    if clusterHost {
      let ready = ClusterReady(
        contextLength: context, vocabularySize: info.vocabularySize, workerPIDs: pool.workerPIDs)
      try write(ready, pool: pool)
    }
    try ClusterBatchInput.read(pool: pool) { prompts in
      let interval = AppLogger.signposter()
      let state = interval.beginInterval("ClusterBatch", id: interval.makeSignpostID())
      defer { interval.endInterval("ClusterBatch", state) }
      let width = ClusterLoadOptions.sessionLimit(ranks: peers.count, ring: ring)
      var output = Data("[".utf8)
      var start = 0
      while start < prompts.count {
        var end = start + 1
        // Finish an earlier turn before starting its repeat or extension.
        while end < min(start + width, prompts.count),
          !prompts[start..<end].contains(where: { prompts[end].starts(with: $0) })
        {
          end += 1
        }
        let group = try evaluateGroup(prompts[start..<end], peers: peers, info: info)
        for request in group {
          var result = try request.finish()
          result.rebalance = rebalance
          try append(result, to: &output, first: request.id == 0)
        }
        start = end
      }
      output.append(contentsOf: "]\n".utf8)
      try ClusterBatchOutput.write(output, pool: pool)
    }
  }

  private func append(_ result: Result, to output: inout Data, first: Bool) throws {
    let item = try JSONEncoder().encode(result)
    if !first { output.append(contentsOf: ",".utf8) }
    let trailer = 2
    guard item.count <= ClusterLoadOptions.maximumLineBytes - output.count - trailer else {
      throw ValidationError("Submit fewer prompts or request fewer tokens per cluster batch.")
    }
    output.append(item)
  }

  private func evaluateGroup(
    _ prompts: ArraySlice<[Int32]>, peers: [Peer], info: ClusterWorker.Ready
  ) throws -> [Request] {
    var requests: [Request] = []
    for id in prompts.indices {
      let prompt = prompts[id]
      let prefix = try agreedPrefix(peers, prompt: prompt, id: id)
      let generation = try ClusterGeneration(
        prompt: prompt,
        maximum: maxTokens,
        contextLength: clusterContextLength ?? info.contextLength,
        vocabularySize: info.vocabularySize,
        stopTokens: info.stopTokens.union(stopToken),
        cachedTokens: prefix)
      requests.append(
        Request(
          id: id,
          prefix: prefix,
          generation: generation,
          peers: peers,
          singleStep: !clusterHost && maxTokens == 1))
    }
    if ring {
      try runRing(requests)
    } else {
      try runPipeline(requests, ranks: peers.count)
    }
    log.info("cluster.group_finished count=\(requests.count, privacy: .public)")
    return requests
  }

  private func agreedPrefix(_ peers: [Peer], prompt: [Int32], id: Int) throws -> Int {
    for peer in peers {
      try peer.channel.send(ClusterWorker.Command.begin(id: id, tokens: prompt))
    }
    var positions = Set<Int>()
    for peer in peers {
      guard let count = try peer.channel.receive(Int.self), prompt.indices.contains(count) else {
        throw ValidationError("Worker \(peer.timing.peer) did not confirm its prompt prefix.")
      }
      positions.insert(count)
    }
    guard positions.count == 1, let accepted = positions.first else {
      throw ValidationError("Workers disagree on the cached prompt length.")
    }
    return accepted
  }

  private func runRing(_ requests: [Request]) throws {
    // Ring messages lack request IDs. Finish each exchange on all ranks before switching.
    while requests.contains(where: { !$0.finished }) {
      for request in requests where !request.finished {
        try Task.checkCancellation()
        let command = ClusterWorker.Command.step(id: request.id, prefill: request.prefill)
        let output = try evaluateRing(
          &request.peers, generation: request.generation, command: command)
        try request.accept(output)
      }
    }
  }

  private func runPipeline(_ requests: [Request], ranks: Int) throws {
    var pipeline = try ClusterPipeline(ranks: ranks, requests: requests.count)
    while true {
      try Task.checkCancellation()
      let stages = try pipeline.next()
      guard !stages.isEmpty else { return }
      let operations = stages.map { exchange($0, request: requests[$0.request]) }
      try ClusterPipeline.exchange(operations) { index, reply in
        let stage = stages[index]
        let request = requests[stage.request]
        request.peers[stage.rank] = reply.peer
        if stage.rank == ranks - 1 {
          try request.accept(reply.payload)
        } else {
          guard case .activations = reply.payload else {
            throw ValidationError("An intermediate worker must return activations.")
          }
          request.payload = reply.payload
        }
      }
      for stage in stages {
        try pipeline.complete(stage, finished: requests[stage.request].finished)
      }
    }
  }

  private func exchange(_ stage: ClusterPipeline.Stage, request: Request) -> Exchange {
    let target = request.peers[stage.rank]
    let prefill = request.prefill
    let command = ClusterWorker.Command.step(id: request.id, prefill: prefill)
    let step = ClusterWorker.Step(
      input: request.payload,
      position: request.generation.position,
      returnLogits: request.singleStep)
    return {
      var peer = target
      let start = ContinuousClock.now
      let sent = try peer.channel.sendStep(step, command: command)
      let payload = try peer.receive(start: start, sent: sent, prompt: prefill)
      return (peer, payload)
    }
  }
}
