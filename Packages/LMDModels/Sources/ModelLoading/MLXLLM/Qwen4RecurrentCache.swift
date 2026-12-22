//
//  Qwen4RecurrentCache.swift
//  MLXLLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon

// Verification replays the accepted prefix to restore both recurrent and n-gram state.
public final class Qwen4RecurrentCache: ArraysCache {
  private var verificationStart: Int?
  public var isArmed: Bool { verificationStart != nil }
  private var replay: ((Int, Qwen4RecurrentCache) -> Void)?

  func capture(slots: Int, forward: @escaping (Int, Qwen4RecurrentCache) -> Void) {
    guard isArmed else { return }
    let prefix = (0..<slots).map { self[$0] }
    let length = offset
    replay = { count, target in
      target.offset = length
      for (index, array) in prefix.enumerated() { target[index] = array }
      forward(count, target)
    }
  }

  public func armRollback(prefixLen: Int) {
    offset = prefixLen
    verificationStart = prefixLen
    replay = nil
  }

  /// Rebuild an intermediate state without consuming the rollback for this verification pass.
  public func verificationState(at position: Int) -> [MLXArray]? {
    guard let verificationStart, let replay, verificationStart >= 0,
      position > verificationStart, position <= offset
    else { return nil }
    let current = state
    if position == offset { return current.map { $0[.ellipsis] } }
    let snapshot = Qwen4RecurrentCache(size: current.count)
    snapshot.setRecurrentState(recurrentState)
    replay(position - verificationStart, snapshot)
    return snapshot.state
  }

  override public func copy() -> any KVCache {
    let result = Qwen4RecurrentCache(size: 0)
    copyContents(to: result)
    result.verificationStart = verificationStart
    result.replay = replay
    return result
  }

  public func rollback(nAccepted: Int) {
    let restore = replay
    precondition(restore != nil, "Qwen4 rollback requires a verification pass.")
    clearTransients()
    restore.unsafelyUnwrapped(nAccepted + 1, self)
  }

  public func clearTransients() {
    verificationStart = nil
    replay = nil
  }
}
