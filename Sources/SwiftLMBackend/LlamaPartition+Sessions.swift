//
//  LlamaPartition+Sessions.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLX

private let log = AppLogger.logger(category: "LlamaPartitionSessions")

extension LlamaPartition {
  private struct Request {
    let tokens: [Int32]
    let session: Session
  }

  /// One worker evaluates commands in order. Requests can alternate between steps.
  public final class Sessions {
    private let rank: Rank
    private var active: [Int: Request] = [:]
    private var previous: Request?

    public init(rank: Rank) {
      self.rank = rank
    }

    public func begin(id: Int, tokens: [Int32]) throws -> Int {
      guard id >= 0, active[id] == nil else {
        throw InvalidInput("Choose a nonnegative request ID that is not already active.")
      }
      guard !tokens.isEmpty, tokens.count <= rank.contextLength,
        tokens.allSatisfy({ $0 >= 0 && $0 < rank.vocabularySize })
      else { throw InvalidInput("Check prompt length and token IDs against the model.") }

      let session: Session
      if let previous {
        // Replay the last token on an exact hit to compute its logits.
        let limit = min(previous.tokens.count, tokens.count - 1)
        var common = 0
        while common < limit, previous.tokens[common] == tokens[common] { common += 1 }
        // Every rank must resume at the same token, including ranks with only attention layers.
        if rank.model.hybrid?.hasRecurrentLayers == true, common < previous.tokens.count - 1 {
          common = 0
        }
        session = try rank.fork(previous.session, prefixLength: common)
      } else {
        session = rank.makeSession()
      }
      active[id] = Request(tokens: tokens, session: session)
      log.debug("cluster.session_started id=\(id, privacy: .public)")
      return session.position
    }

    public func step(id: Int, prefill: Bool) throws -> WorkerStep {
      guard let request = active[id] else { throw InvalidInput("Unknown cluster request ID.") }
      let offset = request.session.position
      guard prefill == (offset < request.tokens.count) else {
        throw InvalidInput("Process the prompt exactly once before decoding.")
      }
      let suffix = prefill ? request.tokens.dropFirst(offset) : nil
      return WorkerStep(session: request.session, suffix: suffix)
    }

    public func finish(id: Int, retain: Bool = true) throws {
      guard let request = active[id], request.session.promptLength == request.tokens.count else {
        throw InvalidInput("Finish an active request after processing its prompt.")
      }
      if retain {
        previous = nil
        let length = request.tokens.count
        if request.session.position == length {
          previous = request
        } else {
          let prompt = try rank.fork(request.session, prefixLength: length)
          previous = Request(tokens: request.tokens, session: prompt)
        }
      }
      active.removeValue(forKey: id)
      log.debug("cluster.session_finished id=\(id, privacy: .public)")
    }
  }

  public struct WorkerStep {
    private let session: Session
    private let suffix: ArraySlice<Int32>?

    public init(session: Session) {
      self.init(session: session, suffix: nil)
    }

    init(session: Session, suffix: ArraySlice<Int32>?) {
      self.session = session
      self.suffix = suffix
    }

    public func forward(_ input: Payload, position: Int) throws -> Payload {
      guard let suffix else { return try session.forward(input, position: position) }
      switch input {
      case .tokens(let ids):
        guard suffix.elementsEqual(ids) else {
          throw InvalidInput("Supply the prompt tokens after the accepted prefix.")
        }
      case .activations(let data, _, _, _):
        let stride = session.rank.model.config.hiddenSize * MemoryLayout<Float>.size
        guard data.count / stride == suffix.count else {
          throw InvalidInput("Match the activation length to the prompt suffix.")
        }
      case .logits:
        throw InvalidInput("Supply prompt tokens or activations.")
      }
      return try session.prefill(input, position: position)
    }

    public func forward(
      tokens: [Int32]?,
      length: Int,
      position: Int,
      receive: ([Int]) throws -> MLXArray,
      send: (MLXArray) throws -> Void
    ) throws -> [Float]? {
      guard let suffix else {
        return try session.forward(
          tokens: tokens, length: length, position: position, receive: receive, send: send)
      }
      guard length == suffix.count else {
        throw InvalidInput("Match the activation length to the prompt suffix.")
      }
      if let tokens, !suffix.elementsEqual(tokens) {
        throw InvalidInput("Supply the prompt tokens after the accepted prefix.")
      }
      return try session.prefill(
        tokens: tokens, length: length, position: position, receive: receive, send: send)
    }
  }
}
