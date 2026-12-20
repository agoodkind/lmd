//
//  ScoringBackend.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXDecisions
import MLXLMCommon

private let log = AppLogger.logger(category: "ScoringBackend")

// MARK: - ScoringOperation

public enum ScoringOperation: Sendable {
  case judgment
  case rerank
  case systemOne
}

// MARK: - ScoringOptions

public struct ScoringOptions: Sendable {
  let modelID: String
  let limit: Int?
  let prefillSize: Int
  public var imagesAllowed = false
  public var stateFormat: RecurrentStatePrecision = .fp32
  public var attentionFormat: AttentionCacheFormat?

  public init(modelID: String, limit: Int?, prefillSize: Int) {
    self.modelID = modelID
    self.limit = limit
    self.prefillSize = prefillSize
  }
}

// MARK: - ScoringBackend

public struct ScoringBackend: Sendable {
  private enum Model: Sendable {
    case language(ModelContainer)
    case encoder(RerankerContainer)
    case d1(DecisionContainer, context: Int)
    case clef(ModelContainer, ClefReadout)
    case d3(ModelContainer, D3Readout)
    case openJev(ModelContainer, OpenJevReadout)
  }

  private let model: Model

  public static func language(_ container: ModelContainer) -> Self {
    Self(model: .language(container))
  }

  public static func encoder(_ container: RerankerContainer) -> Self {
    Self(model: .encoder(container))
  }

  public static func d1(_ container: DecisionContainer, context: Int) -> Self {
    Self(model: .d1(container, context: context))
  }

  @preconcurrency public static func decision(
    in container: ModelContainer,
    textContinuation: @escaping @Sendable () -> LMOutput.State
  ) async throws -> Self? {
    if let readout = try await ClefReadout.loadIfPresent(in: container) {
      return Self(model: .clef(container, readout))
    }
    if let readout = try await D3Readout.loadIfPresent(in: container) {
      return Self(model: .d3(container, readout))
    }
    if let readout = try await OpenJevReadout.loadIfPresent(
      in: container, textContinuation: textContinuation)
    {
      return Self(model: .openJev(container, readout))
    }
    return nil
  }

  private struct DecisionAudioFields: Decodable {
    let audio: JSONValue?
    let audios: [JSONValue]?
  }

  public func validateDecisionAudio(_ data: Data) throws {
    if case .d1 = model { return }
    let fields = try JSONDecoder().decode(DecisionAudioFields.self, from: data)
    guard fields.audio == nil, fields.audios?.isEmpty != false else {
      throw ScoringError("audio", "Load a D1 Omni checkpoint for audio decisions.")
    }
  }

  public func score(
    _ data: Data, operation: ScoringOperation, options: ScoringOptions
  ) async throws -> Data {
    do {
      if operation == .rerank {
        let input = try JSONDecoder().decode(RankingRequest.self, from: data)
        return try await rerank(input, options: options)
      }
      return try await decide(data, systemOne: operation == .systemOne, options: options)
    } catch let DecisionError.inputTooLong(count, limit) {
      throw ScoringContextLimit(message: "D1 needs \(count) input tokens. The limit is \(limit).")
    } catch is DecisionImages.ContextLimit {
      throw ScoringContextLimit(message: "The images exceed the decision context limit.")
    } catch is DecisionScorer.ClefContextLimit {
      throw ScoringContextLimit(message: "The Clef question schema exceeds the context limit.")
    } catch is OpenJevReadout.ContextLimit {
      throw ScoringContextLimit(
        message: "The OpenJev prompts exceed the context or batch token limit.")
    } catch is DecisionScorer.D3ContextLimit {
      throw ScoringContextLimit(message: "The D3 prompts exceed the context or batch token limit.")
    }
  }

  private func rerank(_ input: RankingRequest, options: ScoringOptions) async throws -> Data {
    switch model {
    case .encoder(let encoder):
      return try await input.scoreEncoder(
        encoder, prefillSize: options.prefillSize, limit: options.limit)
    case .language(let container):
      let reranker = try await RankingRequest.reranker(
        container: container, modelID: options.modelID, limit: options.limit)
      return try await input.score(using: reranker, prefillSize: options.prefillSize)
    default:
      throw wrongOperation
    }
  }

  private var wrongOperation: ScoringError {
    switch model {
    case .d1: ScoringError("model", "Use /v1/systemone for D1.")
    case .clef: ScoringError("model", "Use /v1/systemone for Clef.")
    case .d3: ScoringError("model", "Use /v1/systemone for Decision 3.0.")
    case .openJev: ScoringError("model", "Use /v1/systemone for OpenJev.")
    case .encoder, .language: ScoringError("model", "Use a language model for decisions.")
    }
  }

  private func decide(_ data: Data, systemOne: Bool, options: ScoringOptions) async throws -> Data {
    log.debug("scoring.decision_started model=\(options.modelID, privacy: .public)")
    if case .language(let container) = model {
      let scorer = DecisionScorer(
        modelID: options.modelID,
        limit: options.limit,
        prefillSize: options.prefillSize,
        stateFormat: options.stateFormat,
        attentionFormat: options.attentionFormat)
      return try await scorer.run(data, systemOne: systemOne, container: container)
    }
    guard systemOne else { throw wrongOperation }
    let limit: Int?
    if case .d1(_, let context) = model {
      limit = min(context, options.limit ?? context)
    } else {
      limit = options.limit
    }
    let scorer = DecisionScorer(
      modelID: options.modelID, limit: limit, prefillSize: options.prefillSize)
    switch model {
    case .d1(let container, _):
      return try await scorer.d1Answers(
        data, container: container, imagesAllowed: options.imagesAllowed)
    case let .clef(container, readout):
      return try await scorer.clefAnswers(data, container: container, readout: readout)
    case let .openJev(container, readout):
      return try await scorer.openJevAnswers(data, container: container, readout: readout)
    case let .d3(container, readout):
      return try await scorer.d3Answers(data, container: container, readout: readout)
    case .language, .encoder:
      throw wrongOperation
    }
  }
}
