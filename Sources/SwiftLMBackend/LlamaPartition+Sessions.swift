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
import SwiftLMCore

private let log = AppLogger.logger(category: "LlamaPartitionSessions")

extension LlamaPartition {
  private struct Request {
    let tokens: [Int32]
    let session: Session

    func reusablePrefix(for prompt: [Int32], recurrent: Bool) -> Int {
      // Replay the final token to compute logits on an exact hit.
      let limit = min(tokens.count, prompt.count - 1)
      var length = 0
      while length < limit, tokens[length] == prompt[length] { length += 1 }
      // Recurrent checkpoints exist only immediately before and after the final token.
      if recurrent, length < tokens.count - 1 { return 0 }
      return length
    }
  }

  /// One worker evaluates commands in order. Requests can alternate between steps.
  public final class Sessions {
    private let rank: Rank
    private var active: [Int: Request] = [:]
    private var retained: [Request] = []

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

      let session = try resume(tokens)
      active[id] = Request(tokens: tokens, session: session)
      log.debug(
        "cluster.session_started id=\(id, privacy: .public) reused=\(session.position, privacy: .public)"
      )
      return session.position
    }

    private func resume(_ tokens: [Int32]) throws -> Session {
      // Every rank uses the model-wide schedule and breaks ties by recency.
      let recurrent = rank.model.hybrid?.hasRecurrentLayers == true
      var selected: Int?
      var longest = 0
      for index in retained.indices.reversed() {
        let length = retained[index].reusablePrefix(for: tokens, recurrent: recurrent)
        if length > longest {
          selected = index
          longest = length
        }
      }
      guard let selected else { return rank.makeSession() }
      let session = try rank.fork(retained[selected].session, prefixLength: longest)
      let hit = retained.remove(at: selected)
      retained.append(hit)
      return session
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

    private func makeRoom(for tokens: [Int32]) {
      if let duplicate = retained.firstIndex(where: { $0.tokens == tokens }) {
        retained.remove(at: duplicate)
        return
      }
      // A longer recurrent checkpoint cannot restore an earlier turn.
      guard retained.count == ClusterLoadOptions.retainedPromptCount else { return }
      // Prefer replacing a related turn before evicting a different conversation.
      let related = retained.firstIndex { entry in
        tokens.starts(with: entry.tokens) || entry.tokens.starts(with: tokens)
      }
      retained.remove(at: related ?? retained.startIndex)
    }

    public func finish(id: Int, retain: Bool = true) throws {
      guard let request = active[id], request.session.promptLength == request.tokens.count else {
        throw InvalidInput("Finish an active request after processing its prompt.")
      }
      if retain {
        try Task.checkCancellation()
        makeRoom(for: request.tokens)
        let length = request.tokens.count
        if request.session.position == length {
          retained.append(request)
        } else {
          let prompt = try rank.fork(request.session, prefixLength: length)
          retained.append(Request(tokens: request.tokens, session: prompt))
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
