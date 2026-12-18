//
//  EmbeddingHost.swift
//  lmd-model-host
//
//  Serves embedding requests in-process. The host builds a ModelDescriptor for
//  the model path the broker passed in argv, loads the MLX embedding backend
//  through the same factory the broker used to use in-process, and answers each
//  BackendRequest with one `vectors` frame, a `usage` frame, and a terminal
//  `done`, or a single `failed` frame on any error.
//

import AppLogger
import Dispatch
import Foundation
import SwiftLMBackend
import SwiftLMCore
import SwiftLMEmbed
import SwiftLMHostProtocol
import SwiftLMMetrics
import SwiftLMTrace

private let log = AppLogger.logger(category: "EmbeddingHost")

/// In-process embedding serving for `lmd-model-host`. Holds the loaded backend
/// and turns a `BackendRequest` into the broker-facing frame sequence.
actor EmbeddingHost: ChatRequestHost {
  private let modelPath: String
  private let admittedContextLength: Int?
  let tuning: EmbeddingRuntimeTuning
  private let queue: EmbeddingJobQueue
  private var backend: EmbeddingBackendProtocol?
  // mlx 0.32 keeps Metal command encoders in thread-local storage, so every
  // MLX GPU call (model launch and each forward) must run on one fixed OS
  // thread or the second request faults with "no Stream(gpu, 0) in current
  // thread". This executor pins all embedding GPU work to that one thread.
  private let gpuThread: (any TaskExecutor)?

  init(
    modelPath: String,
    tuning: EmbeddingRuntimeTuning = .fallback,
    admittedContextLength: Int? = nil,
    backend: EmbeddingBackendProtocol? = nil,
    gpuThread: (any TaskExecutor)? = GPUThread()
  ) {
    self.gpuThread = gpuThread
    self.backend = backend
    self.modelPath = modelPath
    self.admittedContextLength = admittedContextLength
    self.tuning = tuning
    self.queue = EmbeddingJobQueue(
      maxConcurrent: admittedContextLength == nil ? tuning.maxConcurrentForwards : 1,
      laneEnabled: tuning.priorityLaneEnabled
    )
  }

  /// Build the descriptor and load the embedding backend. The catalog keys a
  /// model's identity on its real path, so `id` and `path` are both the model
  /// path here; the helper never needs the catalog's slug or size for serving.
  func load() async throws {
    let descriptor = ModelDescriptor(
      id: modelPath,
      displayName: (modelPath as NSString).lastPathComponent,
      path: modelPath,
      kind: .embedding
    )
    let backend = try EmbeddingBackendFactory.makeBackend(
      descriptor: descriptor,
      tuning: self.tuning,
      admittedContextLength: admittedContextLength
    )
    try await withTaskExecutorPreference(gpuThread) {
      try await backend.launch()
    }
    self.backend = backend
    let sliceLimit = self.tuning.sliceMaxTokens
    log.notice(
      "embedding.host_tuning slot_budget=\(self.tuning.slotBudget, privacy: .public) max_rows=\(self.tuning.maxRows, privacy: .public) slice_max=\(sliceLimit, privacy: .public) forwards=\(self.tuning.maxConcurrentForwards, privacy: .public) lane=\(self.tuning.priorityLaneEnabled, privacy: .public)"
    )
  }

  /// Apply a battery throttle level to the loaded backend so it shrinks the MLX
  /// allocator cache at `hard` and restores it otherwise, the behavior the
  /// in-process router drove before embedding moved to this helper. A no-op when
  /// the backend has not loaded yet; the level the broker resends after load
  /// recovers the state.
  func applyPowerThrottle(_ level: ThrottleLevel) {
    let mapped: PowerThrottleLevel
    switch level {
    case .none:
      mapped = .none
    case .mild:
      mapped = .mild
    case .hard:
      mapped = .hard
    }
    backend?.applyPowerThrottle(mapped)
  }

  func serve(_ request: BackendRequest, send: @escaping @Sendable (BackendFrame) -> Void) async {
    let response = await frames(for: request)
    response.forEach(send)
  }

  /// Run one embedding request and return the frames to send back, in order.
  /// Decoding, the forward pass, and encoding all happen here; any thrown error
  /// is mapped to a single `failed` frame by the caller.
  func frames(for request: BackendRequest) async -> [BackendFrame] {
    await SwiftLMMetrics.withRequestSpan(
      "embedding.request",
      modelID: modelPath,
      modelKind: "embedding",
      requestID: request.requestID
    ) {
      if request.endpointPath == OpenAIRerankRequest.path {
        return await rerankFrames(for: request)
      }
      return await framesInSpan(for: request)
    }
  }

  private func rerankFrames(for request: BackendRequest) async -> [BackendFrame] {
    let requestID = request.requestID
    guard let reranker = backend as? MLXEmbeddingBackend else {
      return [.failed(requestID: requestID, message: "ColQwen2.5 model has not loaded.")]
    }
    return await withTaskExecutorPreference(gpuThread) {
      await ColQwenRerankResponse.frames(request, using: reranker)
    }
  }

  private func framesInSpan(for request: BackendRequest) async -> [BackendFrame] {
    let requestStartedAt = Date()
    let requestStartedNanoseconds = DispatchTime.now().uptimeNanoseconds
    func record(_ outcome: String, _ attributes: [String: String]) {
      recordRequestSpan(
        request: request,
        startedAt: requestStartedAt,
        startedNanoseconds: requestStartedNanoseconds,
        outcome: outcome,
        attributes: attributes)
    }
    func cancelled() -> [BackendFrame] {
      record("cancelled", [:])
      return [.failed(requestID: request.requestID, message: "Embedding request canceled.")]
    }
    if Task.isCancelled { return cancelled() }
    guard let backend else {
      record("failed", ["error": "embedding model not loaded"])
      return [.failed(requestID: request.requestID, message: "embedding model not loaded")]
    }
    let inputs: [OpenAIEmbeddingRequest.Item]
    do {
      inputs = try JSONDecoder().decode(OpenAIEmbeddingRequest.self, from: request.openAIBody).items
    } catch {
      record("failed", ["error": "bad embeddings input: \(error)"])
      return [.failed(requestID: request.requestID, message: "bad embeddings input: \(error)")]
    }
    let tokenCounts = inputs.map { item in
      item.hasMedia ? max(1, tuning.sliceMaxTokens) : backend.countTokens(inputs: [item.text ?? ""])
    }
    let realTokens = tokenCounts.reduce(0, +)
    let priority =
      inputs.count <= tuning.priorityMaxInputs || realTokens < tuning.priorityMaxTokens
    let result: EmbeddingForwardResult
    let frame: BackendFrame
    do {
      result = try await embedInSlices(
        backend: backend,
        inputs: inputs,
        tokenCounts: tokenCounts,
        priority: priority,
        requestID: request.requestID
      )
      frame = try result.output.frame(requestID: request.requestID)
    } catch is CancellationError {
      return cancelled()
    } catch MatrixBlobError.payloadTooLarge {
      let message = "Reduce the number or length of ColQwen2.5 items in the request."
      record("rejected", ["error": message])
      return [
        .failed(requestID: request.requestID, message: EmbeddingErrorEnvelope.invalidInput(message))
      ]
    } catch let failure as EmbeddingMediaError {
      record("rejected", ["error": failure.description])
      return [
        .failed(
          requestID: request.requestID,
          message: EmbeddingErrorEnvelope.invalidInput(failure.description))
      ]
    } catch let tooLong as EmbeddingInputTooLong {
      // Over-length input is a client error, not a server failure. Carry the
      // shared code so the broker returns an OpenAI-style 400 instead of a 503.
      record(
        "rejected",
        [
          "error": EmbeddingErrorEnvelope.contextLengthCode,
          "input_index": "\(tooLong.index)",
          "token_count": "\(tooLong.tokenCount)",
          "limit": "\(tooLong.limit)",
        ])
      return [
        .failed(
          requestID: request.requestID,
          message: EmbeddingErrorEnvelope.contextLengthMessage(
            limit: tooLong.limit,
            tokenCount: tooLong.tokenCount,
            index: tooLong.index
          )
        )
      ]
    } catch {
      if Task.isCancelled { return cancelled() }
      record("failed", ["error": "embed failed: \(error)", "input_count": "\(inputs.count)"])
      return [.failed(requestID: request.requestID, message: "embed failed: \(error)")]
    }
    if Task.isCancelled { return cancelled() }
    record(
      "completed",
      [
        "input_count": "\(inputs.count)",
        "vector_count": "\(result.output.vectorCount)",
      ])
    // The forward pass already tokenized the inputs, so report the real token
    // count it returned. Embeddings have no completion tokens.
    return [
      frame,
      .usage(requestID: request.requestID, promptTokens: result.realTokens, completionTokens: 0),
      .done(requestID: request.requestID),
    ]
  }

  /// Runs the forward passes of one request. A batch request above
  /// `tuning.sliceMaxTokens` runs one forward per slice and releases the queue slot
  /// after each slice. A waiting priority request acquires the slot before the
  /// next slice, because all forwards run on one GPU thread.
  private func embedInSlices(
    backend: EmbeddingBackendProtocol,
    inputs: [OpenAIEmbeddingRequest.Item],
    tokenCounts: [Int],
    priority: Bool,
    requestID: UUID
  ) async throws -> EmbeddingForwardResult {
    let ranges: [Range<Int>]
    if priority || !tuning.priorityLaneEnabled {
      ranges = [0..<inputs.count]
    } else {
      ranges = EmbeddingSlicePlan.ranges(tokenCounts: tokenCounts, maxTokens: tuning.sliceMaxTokens)
    }
    var output = EmbeddingSlices()
    var realTokens = 0
    for range in ranges {
      let slice = Array(inputs[range])
      guard await queue.acquire(priority: priority) else { throw CancellationError() }
      let result: EmbeddingForwardResult
      do {
        result = try await withTaskExecutorPreference(gpuThread) {
          try await TraceTaskLocal.$requestID.withValue(requestID) {
            try Task.checkCancellation()
            if slice.contains(where: \.hasMedia) {
              guard let mlx = backend as? MLXEmbeddingBackend else {
                throw EmbeddingMediaError.unsupported
              }
              return try await mlx.embed(items: slice)
            }
            return try await backend.embed(inputs: slice.map { $0.text ?? "" })
          }
        }
      } catch let tooLong as EmbeddingInputTooLong {
        await queue.release()
        throw EmbeddingInputTooLong(
          index: tooLong.index + range.lowerBound,
          tokenCount: tooLong.tokenCount,
          limit: tooLong.limit
        )
      } catch {
        await queue.release()
        throw error
      }
      await queue.release()
      try Task.checkCancellation()
      try output.append(result.output)
      realTokens += result.realTokens
    }
    return EmbeddingForwardResult(output: output.result, realTokens: realTokens)
  }

  private func recordRequestSpan(
    request: BackendRequest,
    startedAt: Date,
    startedNanoseconds: UInt64,
    outcome: String,
    attributes: [String: String]
  ) {
    let finishedNanoseconds = DispatchTime.now().uptimeNanoseconds
    SwiftLMMetrics.sink.recordRequestSpan(
      name: "embedding.request",
      modelID: modelPath,
      modelKind: "embedding",
      requestID: request.requestID,
      startedAt: startedAt,
      durationMilliseconds: Double(finishedNanoseconds - startedNanoseconds) / 1_000_000,
      attributes: attributes.merging(["outcome": outcome]) { current, _ in current }
    )
  }
}
