//
//  MTPTokenIterator.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

public struct MTPTokenIterator: TokenIteratorProtocol {

  private var inputTokens: LMInput.Text
  private let model: any MTPLanguageModel

  public private(set) var state: LMOutput.State?
  private var cache: [KVCache]
  private var mtpCaches: [[KVCache]]
  private let quantizeKVCache: (inout [KVCache]) -> Void

  private var processor: LogitProcessor?
  private let sampler: LogitSampler

  public private(set) var tokenCount = 0
  public let maxTokens: Int?
  private var reasoningCounter: ReasoningTokenCounter?

  public var reasoningTokenCount: Int? { reasoningCounter?.count }

  public mutating func recordEmittedToken(_ token: Int) {
    reasoningCounter?.record(token)
    processor?.didEmit(token: token)
  }

  private let numMTPTokens: Int

  private var mtpLogits: [MLXArray]?

  private var pendingTokens = [Int]()
  private var pendingIndex = 0

  public var recordsDraftTokens: Bool { true }
  public private(set) var acceptedDraftTokens: Int = 0
  public private(set) var totalDraftTokens: Int = 0
  public private(set) var promptPrefillTime: TimeInterval = 0.0

  public init(
    input: LMInput,
    model: any MTPLanguageModel,
    cache: [KVCache]?,
    parameters: GenerateParameters,
    numMTPTokens: Int
  ) throws {
    self.inputTokens = input.text
    self.model = model
    self.cache = try parameters.mtpCache(for: model, cache: cache)
    self.mtpCaches = model.makeMTPCaches(parameters: parameters)
    self.sampler = parameters.sampler()
    self.processor = GenerationComponents().logitProcessor(parameters: parameters, model: model)

    self.maxTokens = parameters.maxTokens
    self.reasoningCounter = parameters.reasoningCounter
    self.numMTPTokens = numMTPTokens

    self.quantizeKVCache = { cache in
      maybeQuantizeKVCache(
        cache: &cache,
        kvBits: parameters.kvBits,
        kvGroupSize: parameters.kvGroupSize,
        quantizedKVStart: parameters.quantizedKVStart,
        kvScheme: parameters.kvScheme
      )
    }

    let start = Date.timeIntervalSinceReferenceDate
    try prepare(input: input, prefill: parameters.prefill)
    promptPrefillTime = Date.timeIntervalSinceReferenceDate - start
  }

  private mutating func prepare(input: LMInput, prefill: PrefillParameters) throws {
    processor?.prompt(input.text.tokens)

    switch try model.prepare(input, cache: cache, state: state, prefill: prefill) {
    case .tokens(let tokens):
      inputTokens = tokens
    case .logits(let result):
      var logits = result.logits[0..., -1, 0...]
      logits = processor?.process(logits: logits) ?? logits
      let token = sampler.sample(logits: logits)
      processor?.didSample(token: token)
      inputTokens = .init(tokens: token)
      state = result.state
    }
  }

  private mutating func sampleFirstToken() {
    let mtpResult = model.callMTP(inputTokens.tokens[.newAxis], cache: cache, mtpCaches: mtpCaches)
    guard !mtpResult.isEmpty else { return }

    let mainLogits = mtpResult[0]
    var logits = mainLogits[0..., -1, 0...]
    logits = processor?.process(logits: logits) ?? logits
    let token = sampler.sample(logits: logits)
    processor?.didSample(token: token)

    pendingTokens.append(token.item(Int.self))
    inputTokens = .init(tokens: token)

    self.mtpLogits =
      mtpResult.count > 1 ? mtpResult.dropFirst().map { $0[0..., -1, 0...] } : nil

    var evalArrays = [token]
    if let mtpLogits = self.mtpLogits { evalArrays.append(contentsOf: mtpLogits) }
    eval(evalArrays)

    quantizeKVCache(&cache)
    for index in mtpCaches.indices {
      quantizeKVCache(&mtpCaches[index])
    }
  }

  private func propose(_ numDraft: Int) -> ([MLXArray], [MLXArray]) {
    var draftTokens = [MLXArray]()
    var draftProcessedLogits = [MLXArray]()
    if let previousMTP = mtpLogits, !previousMTP.isEmpty {
      let countToSample = Swift.min(numDraft, previousMTP.count)
      var draftProcessor = processor?.copy()
      for index in 0..<countToSample {
        var draftLogit = previousMTP[index]
        draftLogit = draftProcessor?.process(logits: draftLogit) ?? draftLogit
        let draftToken = sampler.sampleForVerification(&draftLogit)
        draftProcessor?.didSample(token: draftToken)
        draftTokens.append(draftToken)
        draftProcessedLogits.append(draftLogit)
      }
    }
    return (draftTokens, draftProcessedLogits)
  }

  private mutating func speculateRound() {
    let remaining = maxTokens.map { $0 - tokenCount } ?? numMTPTokens
    let numDraft = Swift.min(remaining, numMTPTokens)
    guard numDraft > 0 else {
      return
    }

    let (draftTokens, draftProcessedLogits) = propose(numDraft)
    if draftTokens.isEmpty {
      sampleFirstToken()
      return
    }

    for layer in cache {
      if let mamba = layer as? MambaCache { mamba.checkpoint() }
    }

    let verifyTokens = [inputTokens.tokens] + draftTokens
    let verifyInput = LMInput.Text(tokens: concatenated(verifyTokens))
    let verifyStart = verifyInput.tokens.dim(0) - (draftTokens.count + 1)

    let mtpResult = model.callMTP(
      verifyInput.tokens[.newAxis], cache: cache, mtpCaches: mtpCaches)
    guard !mtpResult.isEmpty else { return }

    let mainLogits = mtpResult[0]

    eval(mainLogits)

    let verified = sampler.verify(
      logits: mainLogits,
      start: verifyStart,
      draft: (draftTokens, draftProcessedLogits),
      processor: &processor,
      pending: &pendingTokens)
    let accepted = verified.accepted
    let finalTokenOut = verified.next
    self.acceptedDraftTokens += accepted
    self.totalDraftTokens += draftTokens.count

    let rejectedCount = draftTokens.count - accepted
    trimPromptCache(cache, numTokens: rejectedCount)
    for mtpCache in mtpCaches {
      trimPromptCache(mtpCache, numTokens: rejectedCount)
    }

    quantizeKVCache(&cache)
    for index in mtpCaches.indices {
      quantizeKVCache(&mtpCaches[index])
    }

    inputTokens = .init(tokens: finalTokenOut)

    if accepted == draftTokens.count, mtpResult.count > 1 {
      self.mtpLogits = mtpResult.dropFirst().map { headLogits in
        headLogits[0..., headLogits.dim(1) - 1, 0...]
      }
    } else {
      self.mtpLogits = nil
    }

    var evalArrays = [finalTokenOut] + draftTokens
    if let mtpLogits = self.mtpLogits { evalArrays.append(contentsOf: mtpLogits) }
    eval(evalArrays)
  }

  public mutating func next() -> Int? {
    if let maxTokens, tokenCount >= maxTokens {
      return nil
    }

    if pendingIndex == pendingTokens.count {
      pendingTokens.removeAll(keepingCapacity: true)
      pendingIndex = 0
      speculateRound()
    }
    guard pendingIndex < pendingTokens.count else { return nil }
    let token = pendingTokens[pendingIndex]
    pendingIndex += 1
    tokenCount += 1
    return token
  }
}
