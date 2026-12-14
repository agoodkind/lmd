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
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterBatch")

extension ClusterInfer {
  struct Peer {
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
        guard let worker = try channel.receive(ClusterWorker.CodingTimes.self) else {
          throw ValidationError("Worker \(timing.peer) did not return JSON timings.")
        }
        transfer = ClusterTransport.Transfer(
          sentBytes: sent.bytes,
          receivedBytes: received.bytes,
          encodingMS: sent.elapsedMS + worker.encodingMS,
          decodingMS: received.elapsedMS + worker.decodingMS
        )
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

    func finish(retain: Bool) throws -> Result {
      for peer in peers {
        try peer.channel.send(ClusterWorker.Command.finish(id: id, retain: retain))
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

  private struct Pending {
    let stage: ClusterPipeline.Stage
    let start: ContinuousClock.Instant
    let sent: ClusterChannel.Coding
  }

  func runBatches(peers: [Peer], info: ClusterWorker.Ready, pool: ClusterWorkerPool) throws {
    try ClusterBatchInput.read(pool: pool) { prompts in
      let interval = AppLogger.signposter()
      let state = interval.beginInterval("ClusterBatch", id: interval.makeSignpostID())
      defer { interval.endInterval("ClusterBatch", state) }
      // Each rank can evaluate one request at a time. Ring steps use every rank.
      let width = ring ? 1 : peers.count
      var results: [Result] = []
      for start in stride(from: 0, to: prompts.count, by: width) {
        let end = min(start + width, prompts.count)
        let group = try evaluateGroup(prompts[start..<end], peers: peers, info: info)
        for request in group {
          results.append(try request.finish(retain: request.id == prompts.count - 1))
        }
      }
      try write(results, pool: pool)
    }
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
        contextLength: info.contextLength,
        vocabularySize: info.vocabularySize,
        stopTokens: info.stopTokens.union(stopToken),
        cachedTokens: prefix)
      requests.append(
        Request(
          id: id,
          prefix: prefix,
          generation: generation,
          peers: peers,
          singleStep: maxTokens == 1))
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
    while requests.contains(where: { !$0.finished }) {
      for request in requests where !request.finished {
        try Task.checkCancellation()
        let command = ClusterWorker.Command.step(id: request.id, prefill: request.prefill)
        for peer in request.peers { try peer.channel.send(command) }
        let output = try evaluateRing(&request.peers, generation: request.generation)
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
      // Start independent ranks before waiting for any reply.
      let pending = try stages.map { try send($0, request: requests[$0.request]) }
      for operation in pending {
        let stage = operation.stage
        let request = requests[stage.request]
        let result = try request.peers[stage.rank].receive(
          start: operation.start, sent: operation.sent, prompt: request.prefill)
        if stage.rank == ranks - 1 {
          try request.accept(result)
        } else {
          request.payload = result
        }
        try pipeline.complete(stage, finished: request.finished)
      }
    }
  }

  private func send(_ stage: ClusterPipeline.Stage, request: Request) throws -> Pending {
    let channel = request.peers[stage.rank].channel
    let start = ContinuousClock.now
    let header = try channel.send(
      ClusterWorker.Command.step(id: request.id, prefill: request.prefill))
    let body = try channel.send(
      ClusterWorker.Step(
        input: request.payload,
        position: request.generation.position,
        returnLogits: request.singleStep))
    let sent = ClusterChannel.Coding(
      bytes: header.bytes + body.bytes, elapsedMS: header.elapsedMS + body.elapsedMS)
    return Pending(stage: stage, start: start, sent: sent)
  }
}
