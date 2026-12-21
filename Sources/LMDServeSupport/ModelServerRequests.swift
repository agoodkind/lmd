//
//  ModelServerRequests.swift
//  LMDServeSupport
//
//  Routes broker requests through the uniform `ModelServer` abstraction while
//  preserving the OpenAI response rendering previously owned by the transitional
//  XPC adapter types.
//

import AppLogger
import Foundation
import SwiftLMCore
import SwiftLMHostProtocol
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ModelServerRequests")

public enum ModelServerChatError: Error, Equatable {
  case hostFailed(message: String)
  case missingResponseStarted
}

public enum ModelServerEmbeddingError: Error, Equatable {
  case contextLengthExceeded(message: String)
  case hostFailed(message: String)
  case invalidInput(message: String)
  case noUsageReturned
  case noVectorsReturned
}

public enum ModelServerVideoChatError: Error, Equatable {
  case hostFailed(message: String)
}

private struct ModelServerChatResponseHeader: Sendable {
  let statusCode: Int
  let contentType: String
}

private actor ModelServerChatHeaderBox {
  private var result: Result<ModelServerChatResponseHeader, Error>?
  private var waiters: [CheckedContinuation<ModelServerChatResponseHeader, Error>] = []

  func wait(cancelling pump: Task<Void, Never>) async throws -> ModelServerChatResponseHeader {
    try await withTaskCancellationHandler {
      let header = try await wait()
      try Task.checkCancellation()
      return header
    } onCancel: {
      pump.cancel()
    }
  }

  private func wait() async throws -> ModelServerChatResponseHeader {
    if let result {
      return try result.get()
    }
    return try await withCheckedThrowingContinuation { continuation in
      waiters.append(continuation)
    }
  }

  func succeed(_ header: ModelServerChatResponseHeader) {
    complete(.success(header))
  }

  func fail(_ error: Error) {
    complete(.failure(error))
  }

  private func complete(_ nextResult: Result<ModelServerChatResponseHeader, Error>) {
    guard result == nil else {
      return
    }
    result = nextResult
    let continuations = waiters
    waiters.removeAll()
    for continuation in continuations {
      continuation.resume(with: nextResult)
    }
  }
}

public func completeChatWithModelServer(
  server: ModelServer,
  request: PreparedChatRequest,
  requestID: UUID,
  headers: [String: String]
) async throws -> BackendChatResult {
  let backendRequest = BackendRequest(
    requestID: requestID,
    kind: .chat,
    openAIBody: request.bodyData,
    stream: request.wantsStream,
    endpointPath: request.endpoint.path,
    headers: headers
  )
  if request.wantsStream {
    return try await streamingChatResult(frames: server.send(backendRequest))
  }
  return try await bufferedChatResult(frames: server.send(backendRequest))
}

public func rerankWithEmbeddingServer(
  server: ModelServer,
  body: Data,
  requestID: UUID
) async throws -> BackendChatResult {
  let request = BackendRequest(
    requestID: requestID,
    kind: .embedding,
    openAIBody: body,
    stream: false,
    endpointPath: OpenAIRerankRequest.path
  )
  return try await bufferedChatResult(frames: server.send(request))
}

// MARK: - EmbeddingServerResult

/// The vectors from one embedding request plus the real prompt token count the
/// host reported in its `usage` frame. `promptTokens` feeds the OpenAI response
/// `usage` fields; callers that only need vectors ignore it.
public struct EmbeddingServerResult: Sendable {
  public let output: EmbeddingOutput
  public let promptTokens: Int

  public init(vectors: [[Float]], promptTokens: Int) {
    self.init(output: .vectors(vectors), promptTokens: promptTokens)
  }

  public init(output: EmbeddingOutput, promptTokens: Int) {
    self.output = output
    self.promptTokens = promptTokens
  }
}

public func embedWithModelServer(
  server: ModelServer,
  inputs: [String],
  requestID: UUID
) async throws -> EmbeddingServerResult {
  let body = try JSONSerialization.data(withJSONObject: ["input": inputs])
  return try await embedWithModelServer(server: server, body: body, requestID: requestID)
}

public func embedWithModelServer(
  server: ModelServer,
  body: Data,
  requestID: UUID
) async throws -> EmbeddingServerResult {
  let request = BackendRequest(
    requestID: requestID,
    kind: .embedding,
    openAIBody: body,
    stream: false
  )
  var decoded: EmbeddingOutput?
  var promptTokens: Int?
  try Task.checkCancellation()
  for try await frame in server.send(request) {
    try Task.checkCancellation()
    switch frame {
    case .vectors(_, let dims, let payload):
      decoded = try .vectors(VectorBlob.decode(dims: dims, payload: payload))
    case let .matrices(_, dims, rows, payload):
      decoded = try .matrices(MatrixBlob.decode(dims: dims, rows: rows, payload: payload))
    case .usage(_, let tokens, _):
      promptTokens = tokens
    case .failed(_, let message):
      if EmbeddingErrorEnvelope.isContextLength(message) {
        throw ModelServerEmbeddingError.contextLengthExceeded(message: message)
      }
      if let reason = EmbeddingErrorEnvelope.invalidReason(message) {
        throw ModelServerEmbeddingError.invalidInput(message: reason)
      }
      throw ModelServerEmbeddingError.hostFailed(message: message)
    case .done:
      break
    default:
      break
    }
  }
  try Task.checkCancellation()
  guard let decoded else {
    throw ModelServerEmbeddingError.noVectorsReturned
  }
  // The usage frame carries the real token count the response must report, so a
  // stream that returns vectors without it is a contract violation, not a silent
  // zero. This can only happen if a host predates the usage frame.
  guard let promptTokens else {
    throw ModelServerEmbeddingError.noUsageReturned
  }
  return EmbeddingServerResult(output: decoded, promptTokens: promptTokens)
}

public func completeVideoChatWithModelServer(
  server: ModelServer,
  request: VideoChatRouteRequest,
  requestID: UUID
) async throws -> BackendChatResult {
  guard request.model.capabilities.videoSamplingFPS != nil else {
    throw VideoChatBackendError.modelMissingVideoSamplingFPS(modelID: request.model.id)
  }
  let backendRequest = BackendRequest(
    requestID: requestID,
    kind: .video,
    openAIBody: request.bodyData,
    stream: request.wantsStream
  )
  if request.wantsStream {
    return try await streamingVideoResult(frames: server.send(backendRequest))
  }
  // Cancellation can end frame iteration before the header or partway through the body.
  let result: BackendChatResult
  do {
    result = try await VideoFrameCodec.decode(frames: server.send(backendRequest))
  } catch {
    try Task.checkCancellation()
    throw error
  }
  try Task.checkCancellation()
  return result
}

/// Rebuild a streaming video result that forwards body chunks to the client as
/// the host produces them. The host's first `chunk` carries the response
/// envelope; every later `chunk` is verbatim SSE bytes yielded as they arrive,
/// so a token reaches the client the moment the host emits it. The host has
/// already serialized the terminal `[DONE]` line into the body, so the rebuilt
/// result does not re-append one.
private func streamingVideoResult(
  frames: AsyncThrowingStream<BackendFrame, Error>
) async throws -> BackendChatResult {
  let headerBox = ModelServerChatHeaderBox()
  let (events, continuation) = AsyncThrowingStream<BackendStreamEvent, Error>.makeStream()
  let task = Task {
    await pumpVideoFrames(frames, into: continuation, headerBox: headerBox)
  }
  continuation.onTermination = { @Sendable _ in task.cancel() }
  let header = try await headerBox.wait(cancelling: task)
  return .streaming(
    statusCode: header.statusCode,
    contentType: header.contentType,
    events: events,
    appendDoneFrame: false,
    lifetimeToken: nil
  )
}

/// Read the host's video frame stream and drive the broker's event stream: the
/// first `chunk` resolves the response envelope on `headerBox`, every later
/// `chunk` is forwarded as verbatim SSE bytes, and a `failed` or absent header
/// finishes the stream with the typed error.
private func pumpVideoFrames(
  _ frames: AsyncThrowingStream<BackendFrame, Error>,
  into continuation: AsyncThrowingStream<BackendStreamEvent, Error>.Continuation,
  headerBox: ModelServerChatHeaderBox
) async {
  var sawHeader = false
  do {
    for try await frame in frames {
      try Task.checkCancellation()
      switch frame {
      case .chunk(_, let data):
        if sawHeader {
          continuation.yield(.rawBytes(data))
          continue
        }
        guard let header = VideoFrameCodec.decodeHeader(data) else {
          let error = VideoFrameCodecError.malformedHeader
          await headerBox.fail(error)
          continuation.finish(throwing: error)
          return
        }
        sawHeader = true
        await headerBox.succeed(
          ModelServerChatResponseHeader(
            statusCode: header.statusCode, contentType: header.contentType))
      case .failed(_, let message):
        let error = VideoFrameCodec.decodeFailure(message: message)
        if !sawHeader {
          await headerBox.fail(error)
        }
        continuation.finish(throwing: error)
        return
      case .done:
        let error = VideoFrameCodecError.missingHeader
        if !sawHeader {
          await headerBox.fail(error)
          continuation.finish(throwing: error)
          return
        }
        continuation.finish()
        return
      default:
        continue
      }
    }
    try Task.checkCancellation()
    if !sawHeader {
      let error = VideoFrameCodecError.missingHeader
      await headerBox.fail(error)
      continuation.finish(throwing: error)
      return
    }
    continuation.finish()
  } catch {
    if !sawHeader {
      await headerBox.fail(error)
    }
    if !Task.isCancelled {
      log.error("video.stream_pump_failed err=\(error, privacy: .public)")
    }
    continuation.finish(throwing: error)
  }
}

public func promptCacheResult(
  server: ModelServer, action: PromptCacheAction
) async throws -> BackendChatResult {
  let request = BackendRequest(
    requestID: UUID(),
    kind: .chat,
    openAIBody: Data(),
    stream: false,
    cacheAction: action
  )
  return try await bufferedChatResult(frames: server.send(request))
}

private func bufferedChatResult(
  frames: AsyncThrowingStream<BackendFrame, Error>
) async throws -> BackendChatResult {
  var header: ModelServerChatResponseHeader?
  var body = Data()
  for try await frame in frames {
    switch frame {
    case .responseStarted(_, let statusCode, let contentType):
      header = ModelServerChatResponseHeader(statusCode: statusCode, contentType: contentType)
    case .chunk(_, let data):
      body.append(data)
    case .failed(_, let message):
      throw ModelServerChatError.hostFailed(message: message)
    case .done:
      guard let header else {
        throw ModelServerChatError.missingResponseStarted
      }
      return .buffered(
        statusCode: header.statusCode,
        contentType: "application/json",
        body: body
      )
    default:
      continue
    }
  }
  try Task.checkCancellation()
  throw ModelServerChatError.missingResponseStarted
}

private func streamingChatResult(
  frames: AsyncThrowingStream<BackendFrame, Error>
) async throws -> BackendChatResult {
  let headerBox = ModelServerChatHeaderBox()
  let (events, continuation) = AsyncThrowingStream<BackendStreamEvent, Error>.makeStream()
  let task = Task {
    var sawHeader = false
    do {
      for try await frame in frames {
        switch frame {
        case .responseStarted(_, let statusCode, let contentType):
          sawHeader = true
          await headerBox.succeed(
            ModelServerChatResponseHeader(statusCode: statusCode, contentType: contentType))
        case .chunk(_, let data):
          continuation.yield(.rawBytes(data))
        case .failed(_, let message):
          let error = ModelServerChatError.hostFailed(message: message)
          if !sawHeader {
            await headerBox.fail(error)
          }
          continuation.finish(throwing: error)
          return
        case .done:
          if !sawHeader {
            await headerBox.fail(ModelServerChatError.missingResponseStarted)
            continuation.finish(throwing: ModelServerChatError.missingResponseStarted)
            return
          }
          continuation.finish()
          return
        default:
          continue
        }
      }
      try Task.checkCancellation()
      if !sawHeader {
        await headerBox.fail(ModelServerChatError.missingResponseStarted)
        continuation.finish(throwing: ModelServerChatError.missingResponseStarted)
        return
      }
      continuation.finish()
    } catch {
      log.error("chat.stream_pump_failed err=\(error, privacy: .public)")
      if !sawHeader {
        await headerBox.fail(error)
      }
      continuation.finish(throwing: error)
    }
  }
  continuation.onTermination = { @Sendable _ in task.cancel() }
  let header = try await headerBox.wait(cancelling: task)
  return .streaming(
    statusCode: header.statusCode,
    contentType: header.contentType,
    events: events,
    appendDoneFrame: false,
    lifetimeToken: nil
  )
}
