//
//  ClusterRingLink.swift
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

private let log = AppLogger.logger(category: "ClusterRingLink")

struct ClusterRingLink {
  struct Rank: Codable {
    let index: Int
    let size: Int
  }

  struct Step: Codable {
    let position: Int
    let length: Int
    let tokens: [Int32]?
    let returnLogits: Bool
  }

  struct Reply: Codable {
    let output: LlamaPartition.Payload?
    let computeMS: Double
    let sendMS: Double
    let sentBytes: Int
    let receiveWaitMS: Double
    let receivedBytes: Int
  }

  private let rank: Rank
  private let group: MLXDistributed.Group
  private static let precisions: [DType] = [.float16, .bfloat16, .float32]

  init(_ rank: Rank, channel: ClusterChannel) throws {
    self.rank = rank
    guard try channel.receive(Bool.self) == true else {
      throw ValidationError("The coordinator did not start the TCP Ring.")
    }
    let start = ContinuousClock.now
    group = try ClusterRing.join(rank: rank.index, size: rank.size)
    try channel.send((ContinuousClock.now - start) / .milliseconds(1))
    log.info("cluster.ring_joined rank=\(rank.index, privacy: .public)")
  }

  func evaluate(
    _ operation: LlamaPartition.WorkerStep,
    channel: ClusterChannel,
    measured: Bool,
    commandDecodingMS: Double
  ) throws -> Bool {
    guard let (step, coding) = try channel.receiveTimed(Step.self) else { return false }
    var start = ContinuousClock.now
    var sentBytes = 0
    var sendMS = 0.0
    var receivedBytes = 0
    var receiveWaitMS = 0.0
    let scores = try operation.forward(
      tokens: step.tokens,
      length: step.length,
      position: step.position,
      receive: { shape in
        let waiting = ContinuousClock.now
        let incoming = try receive(shape)
        start = .now
        receiveWaitMS = (start - waiting) / .milliseconds(1)
        receivedBytes = incoming.bytes
        return incoming.input
      },
      send: { output in
        let sending = ContinuousClock.now
        sentBytes = try send(output)
        sendMS = (ContinuousClock.now - sending) / .milliseconds(1)
      })
    let output = try scores.map { logits -> LlamaPartition.Payload in
      if step.returnLogits { return .logits(logits) }
      return .tokens([try ClusterWorker.bestToken(logits)])
    }
    let computeMS = (ContinuousClock.now - start) / .milliseconds(1) - sendMS
    let sent = try channel.send(
      Reply(
        output: output,
        computeMS: computeMS,
        sendMS: sendMS,
        sentBytes: sentBytes,
        receiveWaitMS: receiveWaitMS,
        receivedBytes: receivedBytes))
    if measured {
      try channel.send(
        ClusterWorker.CodingTimes(
          encodingMS: sent.elapsedMS,
          stepDecodingMS: coding.elapsedMS,
          commandDecodingMS: commandDecodingMS))
    }
    return true
  }

  // MLX requires both ranks to agree on the tensor dtype before receiving the payload.
  private func send(_ output: MLXArray) throws -> Int {
    guard rank.index + 1 < rank.size, let code = Self.precisions.firstIndex(of: output.dtype)
    else { throw ValidationError("Invalid outgoing TCP Ring activation.") }
    let header = MLXArray([Int32(code)])
    try withError {
      eval(MLXDistributed.send(header, to: rank.index + 1, group: group))
      eval(MLXDistributed.send(output, to: rank.index + 1, group: group))
    }
    let count = header.nbytes + output.nbytes
    log.debug("cluster.ring_sent bytes=\(count, privacy: .public)")
    return count
  }

  private func receive(_ shape: [Int]) throws -> (input: MLXArray, bytes: Int) {
    guard rank.index > 0 else { throw ValidationError("Rank zero requires token IDs.") }
    let header = try read([1], dtype: .int32)
    let index = Int(header.item(Int32.self))
    guard Self.precisions.indices.contains(index) else {
      throw ValidationError("Unsupported TCP Ring activation precision.")
    }
    let input = try read(shape, dtype: Self.precisions[index])
    return (input, header.nbytes + input.nbytes)
  }

  private func read(_ shape: [Int], dtype: DType) throws -> MLXArray {
    try withError {
      let result = MLXDistributed.recv(shape, dtype: dtype, from: rank.index - 1, group: group)
      eval(result)
      return result
    }
  }
}
