//
//  TextTokenProgress.swift
//  MLXLMCommon
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

/// Counts accepted tokens even when a decoder buffers text or emits several fragments at once.
public struct TextTokenProgress: Sendable {
  /// The target verifies an entire round before the decoder emits any of its text.
  public var didVerifyMTPRound: (@Sendable (SpeculativeDecodingTelemetry) -> Void)?

  /// Report each token's probabilities before the decoder buffers or emits its text.
  public var didSampleLogProbabilities: (@Sendable (GenerateTokenLogProbabilities) -> Void)?

  private var generated = 0
  private var reasoning: ReasoningTokenCounter?
  private let publish: @Sendable (Int, Int) -> Void

  @preconcurrency public init(
    reasoning: ReasoningTokenCounter? = nil,
    publish: @escaping @Sendable (_ generated: Int, _ reasoning: Int) -> Void
  ) {
    self.reasoning = reasoning
    self.publish = publish
  }

  public mutating func record(_ token: Int) {
    generated += 1
    reasoning?.record(token)
  }

  /// Publish the counts immediately before emitting a decoded text fragment.
  public func willEmitText() { publish(generated, reasoning?.count ?? 0) }
}
