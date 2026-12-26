//
//  MLXVLMVideoBackend.swift
//  SwiftLMBackend
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-09.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hub
import LMDModels
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Synchronization
import Tokenizers

private let videoLog = AppLogger.logger(category: "MLXVLMVideoBackend")

/// In-process VLM video generation backed by mlx-swift-lm.
///
/// The video route samples frames before generation. The Qwen4 processor uses
/// their presentation times to add timestamps to the prompt.
public actor MLXVLMVideoBackend {
  public let model: MLXVLMVideoModelDescriptor
  private var container: ModelContainer?
  private var loading: Task<Void, Error>?
  // mlx 0.32 keeps Metal command encoders in thread-local storage, so the model
  // load, the vision/prefill forward, and every generation step must run on one
  // fixed OS thread or a later eval faults with "no Stream(gpu, 0) in current
  // thread". A synchronous `TokenIterator` loop driven under this executor keeps
  // every step on the one thread, because a bare `Task` for the token loop would
  // not inherit the task-executor preference. See ``GPUThread``.
  private let gpuThread = GPUThread(name: "io.goodkind.lmd.gpu.video")

  public init(model: MLXVLMVideoModelDescriptor) {
    self.model = model
  }

  /// Load the MLX VLM model into this process. The container load runs on the
  /// GPU thread so the model's first encoder is created there, matching every
  /// later forward and generation step.
  public func load() async throws {
    try Task.checkCancellation()
    videoLog.debug("vlm_video.loading model=\(self.model.id, privacy: .public)")
    let pending = loadTask { url in
      await LMDModelTypes.register()
      return try await VLMModelFactory.shared.loadContainer(
        from: url, using: VideoTokenizerLoader())
    }
    try await pending?.value
    try Task.checkCancellation()
  }

  func loadTask(
    using loader: @escaping @Sendable (URL) async throws -> ModelContainer
  ) -> Task<Void, Error>? {
    guard container == nil else { return nil }
    if let loading { return loading }
    let task = Task {
      defer {
        if !Task.isCancelled { loading = nil }
      }
      try Task.checkCancellation()
      let loaded = try await withTaskExecutorPreference(gpuThread) {
        try await loader(self.model.directoryURL)
      }
      try Task.checkCancellation()
      container = loaded
      videoLog.notice(
        "vlm_video.model_loaded model=\(self.model.id, privacy: .public) path=\(self.model.path, privacy: .public)"
      )
    }
    loading = task
    videoLog.info("vlm_video.load_started model=\(self.model.id, privacy: .public)")
    return task
  }

  /// Release the in-process model container.
  public func shutdown() {
    loading?.cancel()
    loading = nil
    container = nil
    videoLog.notice("vlm_video.model_unloaded model=\(self.model.id, privacy: .public)")
  }

  /// Generate one non-streaming OpenAI-compatible assistant response.
  public func complete(
    _ request: MLXVLMVideoCompletionRequest
  ) async throws -> MLXVLMVideoChatCompletionResponse {
    guard !request.returnProgress else { throw MLXVLMVideoBackendError.invalidReturnProgress }
    var content = ""
    var completionInfo: MLXVLMVideoCompletionInfo?
    for try await event in try await stream(request) {
      switch event {
      case .chunk(let text):
        content += text
      case .info(let info):
        completionInfo = info
      case .progress:
        throw MLXVLMVideoBackendError.invalidReturnProgress
      }
    }
    try Task.checkCancellation()
    let metadata = MLXVLMVideoMetadata(request: request)
    videoLog.notice(
      "vlm_video.completion_finished model=\(self.model.id, privacy: .public) videos=\(metadata.videoCount, privacy: .public) max_tokens=\(request.maxTokens, privacy: .public)"
    )
    return MLXVLMVideoChatCompletionResponse(
      model: model.id,
      content: content,
      metadata: metadata,
      completionInfo: completionInfo
    )
  }

  /// Emit text from the GPU thread once it cannot start a stop sequence.
  /// The last event reports the token counts and finish reason.
  public func stream(
    _ request: MLXVLMVideoCompletionRequest
  ) async throws -> AsyncThrowingStream<MLXVLMVideoGenerationEvent, Error> {
    try request.validate()
    try await load()
    return AsyncThrowingStream<MLXVLMVideoGenerationEvent, Error> { continuation in
      // This task only awaits the actor-isolated generation; the GPU steps run
      // under `withTaskExecutorPreference(gpuThread)` inside `generate`. The
      // per-chunk `continuation.yield` is a synchronous enqueue onto the
      // stream's buffer, so invoking it from the GPU thread hands the text to
      // the consumer without moving any GPU step off that thread.
      let task = Task {
        do {
          let completionInfo = try await self.generate(request) { event in
            continuation.yield(event)
          }
          videoLog.notice(
            "vlm_video.generation_finished generated=\(completionInfo.generatedCount, privacy: .public) prompt_s=\(String(format: "%.2f", completionInfo.promptTime), privacy: .public) generate_s=\(String(format: "%.2f", completionInfo.generateTime), privacy: .public) finish=\(completionInfo.finishReason, privacy: .public)"
          )
          continuation.yield(.info(completionInfo))
          continuation.finish()
        } catch {
          videoLog.error(
            "vlm_video.generation_failed model=\(self.model.id, privacy: .public) err=\(error, privacy: .public)"
          )
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { @Sendable _ in
        task.cancel()
      }
    }
  }

  /// Run prompt preparation and the whole token generation loop synchronously on
  /// the single GPU thread, invoking `emit` with each detokenized chunk and
  /// returning completion info. The caller validates the request and loads the
  /// model before invoking this.
  ///
  /// Every MLX call happens inside the `withTaskExecutorPreference(gpuThread)`
  /// scope: `container.prepare` (the vision/prefill forward), `container.perform`
  /// (which builds the `TokenIterator`, runs prefill, and steps every token),
  /// and the final readback. The token loop is a plain `for` over a synchronous
  /// `TokenIterator`, so no inner `Task`, `actor` hop, or `AsyncStream`
  /// continuation moves an `eval` off this thread. `emit` runs inline on the GPU
  /// thread for each chunk, so a streaming caller's `continuation.yield` enqueues
  /// the chunk from this thread.
  private func generate(
    _ request: MLXVLMVideoCompletionRequest,
    emit: @escaping @Sendable (MLXVLMVideoGenerationEvent) -> Void
  ) async throws -> MLXVLMVideoCompletionInfo {
    guard let container else {
      throw MLXVLMVideoBackendError.modelNotLoaded(modelID: model.id)
    }

    return try await withTaskExecutorPreference(gpuThread) {
      // Build the non-Sendable `UserInput` inside this isolation region so it is
      // created and consumed on the GPU thread without crossing back to the
      // actor; `request` is value-type and `@unchecked Sendable`.
      try Task.checkCancellation()
      let started = ContinuousClock.now
      let userInput = request.makeUserInput()
      let preparedInput = try await container.prepare(input: userInput)
      // `LMInput` is non-Sendable, so it must cross into the `perform` body via
      // the non-Sendable overload. The `perform` closure runs inside the
      // container's serial lock on this task's executor (the GPU thread), so the
      // whole generation loop stays on the one thread.
      return try await container.perform(nonSendable: preparedInput) { context, input in
        try Self.runGenerationLoop(
          input: input,
          request: request,
          context: context,
          started: started,
          emit: emit
        )
      }
    }
  }

  /// Drive the synchronous token loop and detokenizer entirely on the calling
  /// thread (the GPU thread), invoking `emit` inline with each detokenized
  /// chunk. The synchronous `TokenIterator` keeps every `eval` on this thread,
  /// and `emit` runs in the loop body on this thread, so the chunk reaches the
  /// caller as soon as the token decodes.
  private static func runGenerationLoop(
    input: LMInput,
    request: MLXVLMVideoCompletionRequest,
    context: ModelContext,
    started: ContinuousClock.Instant,
    emit: @escaping @Sendable (MLXVLMVideoGenerationEvent) -> Void
  ) throws -> MLXVLMVideoCompletionInfo {
    try Task.checkCancellation()
    let settings = VideoGenerationSettings(request: request, context: context, emit: emit)
    let emitText: (String) -> Void = { emit(.chunk($0)) }
    let promptTokenCount = input.text.tokens.size
    var parameters = settings.parameters
    let contextLimit =
      (context.model as? GLM5NextVision)?.maxPositionEmbeddings
      ?? (context.model as? MiniMaxM3VL)?.configuration.text.maxPositionEmbeddings
    let maximum = try VideoGenerationSettings.completionLimit(
      requested: request.maxTokens, prompt: promptTokenCount, context: contextLimit)
    parameters.maxTokens = maximum
    var iterator = try TokenIterator(
      input: input, model: Gemma4VideoPrompt.target(for: context.model), parameters: parameters)
    var stops = VideoStopMatcher(request.stopSequences)

    var detokenizer = NaiveStreamingDetokenizer(tokenizer: context.tokenizer)
    var generationTokenCount = 0
    var stopReason: GenerateStopReason = .cancelled

    var first: (time: ContinuousClock.Instant, count: Int)?
    func consume(_ fragment: String?) -> Bool {
      guard let fragment, !fragment.isEmpty else { return false }
      if first == nil { first = (.now, generationTokenCount) }
      return stops.append(fragment, emit: emitText)
    }

    loop: while !Task.isCancelled {
      if generationTokenCount >= maximum {
        stopReason = .length
        break loop
      }
      let next = iterator.next()
      if generationTokenCount == 0 {
        settings.progress?.finish(promptTokens: promptTokenCount)
      }
      guard let token = next else { break loop }
      if settings.stopIDs.contains(token) {
        stopReason = .stop
        break loop
      }
      generationTokenCount += 1
      detokenizer.append(token: token)
      if consume(detokenizer.next()) {
        stopReason = .stop
        break loop
      }
    }
    // TokenIterator uses asyncEval() to keep the pipeline full; drain it on this
    // thread before returning so no eval lands on another thread later.
    Stream().synchronize()
    try Task.checkCancellation()

    if consume(detokenizer.finish()) { stopReason = .stop }
    stops.finish(emit: emitText)

    let finished = ContinuousClock.now
    let boundary = first?.time ?? finished
    return MLXVLMVideoCompletionInfo(
      promptTokenCount: promptTokenCount,
      generationTokenCount: generationTokenCount,
      promptTime: started.duration(to: boundary) / .seconds(1),
      generateTime: boundary.duration(to: finished) / .seconds(1),
      firstEmissionCount: first?.count ?? generationTokenCount,
      finishReason: MLXVLMVideoCompletionInfo.finishReason(stopReason: stopReason),
      stopSequence: stops.stopSequence
    )
  }
}

// MARK: - VideoGenerationSettings

struct VideoGenerationSettings {
  static func completionLimit(requested: Int, prompt: Int, context: Int?) throws -> Int {
    guard let context else { return requested }
    guard prompt < context else {
      throw VLMError.processing("Shorten the video prompt to leave room for a reply.")
    }
    return min(requested, context - prompt)
  }

  let parameters: GenerateParameters
  let stopIDs: Set<Int>
  let progress: VideoPrefillProgress?

  init(
    request: MLXVLMVideoCompletionRequest,
    context: ModelContext,
    emit: @escaping @Sendable (MLXVLMVideoGenerationEvent) -> Void
  ) {
    let ids = buildStopTokenIds(
      modelConfiguration: context.configuration, tokenizer: context.tokenizer)
    self.init(
      request: request, stopIDs: ids, unknownID: context.tokenizer.unknownTokenId, emit: emit)
  }

  init(
    request: MLXVLMVideoCompletionRequest,
    stopIDs: Set<Int>,
    unknownID: Int?,
    emit: @escaping @Sendable (MLXVLMVideoGenerationEvent) -> Void
  ) {
    var ids = stopIDs
    if let unknownID { ids.insert(unknownID) }
    var sampling = GenerateParameters(
      maxTokens: request.maxTokens, temperature: request.temperature)
    request.sampling?.apply(to: &sampling)
    sampling.serverPenalties = ServerPenalties.self
    if request.ignoreEOS { sampling.suppressedTokenIDs = ids }
    progress = request.returnProgress ? VideoPrefillProgress(emit: emit) : nil
    if let progress {
      sampling.prefill.progress = { processed, total in
        progress.update(processed: processed, total: total)
      }
    }
    parameters = sampling
    self.stopIDs = request.ignoreEOS ? [] : ids
  }
}

// MARK: - VideoPrefillProgress

final class VideoPrefillProgress: Sendable {
  private struct State {
    var total: Int?
    var processed = 0
    var finished = false
  }

  private let state = Mutex(State())
  private let start = ContinuousClock.now
  private let emit: @Sendable (MLXVLMVideoGenerationEvent) -> Void

  init(emit: @escaping @Sendable (MLXVLMVideoGenerationEvent) -> Void) {
    self.emit = emit
  }

  func update(processed: Int, total: Int) {
    state.withLock { current in
      guard !current.finished, !Task.isCancelled, processed > current.processed,
        processed <= total, current.total == nil || current.total == total
      else { return }
      // MLX reports expanded vision positions. Its last callback can precede GPU evaluation.
      current.total = total
      current.processed = processed
      if processed < total { send(processed: processed, total: total) }
    }
  }

  func finish(promptTokens: Int) {
    state.withLock { current in
      guard !current.finished, !Task.isCancelled else { return }
      current.finished = true
      let total = current.total ?? promptTokens
      send(processed: total, total: total)
    }
  }

  private func send(processed: Int, total: Int) {
    let elapsed = start.duration(to: .now) / .milliseconds(1)
    emit(.progress(total: total, processed: processed, timeMs: elapsed))
  }
}

// MARK: - VideoStopMatcher

struct VideoStopMatcher {
  private struct Pattern {
    let sequence: String
    let pattern: [Unicode.Scalar]
    let fallback: [Int]
    var matched = 0

    init(_ stop: String) {
      sequence = stop
      let scalars = Array(stop.unicodeScalars)
      var lengths = Array(repeating: 0, count: scalars.count)
      // A partial match can itself end in a shorter prefix of the same stop string.
      var prefix = 0
      for index in scalars.indices.dropFirst() {
        while prefix > 0, scalars[prefix] != scalars[index] { prefix = lengths[prefix - 1] }
        if scalars[prefix] == scalars[index] { prefix += 1 }
        lengths[index] = prefix
      }
      pattern = scalars
      fallback = lengths
    }

    mutating func match(_ scalar: Unicode.Scalar) -> Bool {
      while matched > 0, pattern[matched] != scalar { matched = fallback[matched - 1] }
      if pattern[matched] == scalar { matched += 1 }
      return matched == pattern.count
    }
  }

  private var patterns: [Pattern]
  private var pending = ArraySlice<Unicode.Scalar>()
  private(set) var stopSequence: String?

  init(_ sequences: [String]) {
    patterns = sequences.filter { !$0.isEmpty }.map(Pattern.init)
  }

  mutating func append(_ chunk: String, emit: (String) -> Void) -> Bool {
    guard stopSequence == nil else { return true }
    guard !patterns.isEmpty else {
      emit(chunk)
      return false
    }
    for scalar in chunk.unicodeScalars {
      pending.append(scalar)
      var completed = 0
      for index in patterns.indices where patterns[index].match(scalar) {
        if patterns[index].matched > completed {
          completed = patterns[index].matched
          stopSequence = patterns[index].sequence
        }
      }
      if completed > 0 {
        pending.removeLast(completed)
        finish(emit: emit)
        return true
      }
    }
    let retained = patterns.map(\.matched).max() ?? 0
    emitPrefix(pending.count - retained, emit: emit)
    return false
  }

  mutating func finish(emit: (String) -> Void) {
    emitPrefix(pending.count, emit: emit)
  }

  private mutating func emitPrefix(_ count: Int, emit: (String) -> Void) {
    guard count > 0 else { return }
    var output = ""
    output.unicodeScalars.append(contentsOf: pending.prefix(count))
    emit(output)
    pending.removeFirst(count)
  }
}

// MARK: - VideoTokenizerLoader

struct VideoTokenizerLoader: MLXLMCommon.TokenizerLoader {
  func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
    let files = LanguageModelConfigurationFromHub(modelFolder: tokenizerDirectory(in: directory))
    guard var config = try await files.tokenizerConfig else {
      throw Tokenizers.TokenizerError.missingConfig
    }
    if let template = config.chatTemplate.string() {
      let compatible = QwenChatTemplate.compatible(template)
      if compatible != template {
        guard var fields = config.dictionary() else {
          throw Tokenizers.TokenizerError.missingConfig
        }
        fields["chat_template"] = .init(compatible)
        config = Config(fields)
        videoLog.debug("video.template_adjusted")
      }
    }
    let tokenizer = try await Tokenizers.PreTrainedTokenizer(
      tokenizerConfig: config, tokenizerData: files.tokenizerData)
    let adapted = #adaptHuggingFaceTokenizer(tokenizer)
    guard let template = config.chatTemplate.string() else { return adapted }
    return TemplateTokenizer(upstream: adapted, template: template)
  }

  private func tokenizerDirectory(in directory: URL) -> URL {
    let manager = FileManager.default
    let filename = "tokenizer.json"
    if manager.fileExists(atPath: directory.appending(path: filename).path) { return directory }
    let compatibility = directory.appending(path: "tokenizer-compat", directoryHint: .isDirectory)
    guard manager.fileExists(atPath: compatibility.appending(path: filename).path) else {
      return directory
    }
    videoLog.debug("video.compatibility_directory_selected")
    return compatibility
  }

  private struct TemplateTokenizer: MLXLMCommon.Tokenizer {
    let upstream: any MLXLMCommon.Tokenizer
    let template: String

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
      upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
      upstream.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? { upstream.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { upstream.convertIdToToken(id) }

    func applyChatTemplate(
      messages: [MLXLMCommon.Message],
      tools: [MLXLMCommon.ToolSpec]?,
      additionalContext: MLXLMCommon.Message?
    ) throws -> [Int] {
      try upstream.applyChatTemplate(
        messages: QwenChatTemplate.messages(messages, template: template),
        tools: tools,
        additionalContext: additionalContext)
    }
  }
}

/// EOS token set assembled from the model configuration and tokenizer. A token
/// in this set ends generation.
private func buildStopTokenIds(
  modelConfiguration: ModelConfiguration,
  tokenizer: MLXLMCommon.Tokenizer
) -> Set<Int> {
  var stopTokenIds = modelConfiguration.eosTokenIds
  if let tokenizerEOS = tokenizer.eosTokenId {
    stopTokenIds.insert(tokenizerEOS)
  }
  for token in modelConfiguration.extraEOSTokens {
    if let id = tokenizer.convertTokenToId(token) {
      stopTokenIds.insert(id)
    }
  }
  return stopTokenIds
}
