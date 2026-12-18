//
//  VideoChatRouting.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-09.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import Hummingbird
import MLXLMCommon
import SwiftLMBackend
import SwiftLMCore
import SwiftLMMetrics
import SwiftLMTrace

private let log = AppLogger.logger(category: "VideoChatRouting")

private let allowedVideoExtensions: Set<String> = [
  "avi",
  "m4v",
  "mkv",
  "mov",
  "mp4",
  "mpeg",
  "mpg",
  "webm",
]
public let maximumVideoFrameCount = 4_096

private struct ValidatedVideoURL {
  let originalURL: URL
  let fileURL: URL
}

public struct OpenAIVideoInput: Equatable, Sendable {
  public let url: URL
  public let fileURL: URL
  public let fps: Double?
  public let maxFrames: Int?
}

public struct OpenAIVideoInspection: Equatable, Sendable {
  public let videos: [OpenAIVideoInput]

  public let containsAudio: Bool

  public init(videos: [OpenAIVideoInput], containsAudio: Bool = false) {
    self.containsAudio = containsAudio
    self.videos = videos
  }

  public var containsVideo: Bool {
    !videos.isEmpty
  }
}

public typealias ChatMediaInspection = OpenAIVideoInspection

public enum OpenAIVideoParseError: Error, Equatable, CustomStringConvertible {
  case videoURLObjectMissing
  case videoURLMissing
  case malformedURL(String)
  case unsupportedURLScheme(String?)
  case nonLocalFileHost(String)
  case relativeFileURL(String)
  case unsupportedExtension(String)
  case fileNotFound(String)
  case notRegularFile(String)
  case fileNotReadable(String)
  case invalidFPS
  case invalidMaxFrames

  public var description: String {
    switch self {
    case .videoURLObjectMissing:
      return "`video_url` content must include a video_url object"
    case .videoURLMissing:
      return "`video_url.url` must be a string"
    case .malformedURL(let value):
      return "`video_url.url` is not a valid URL: \(value)"
    case .unsupportedURLScheme(let scheme):
      return "`video_url.url` must use the file scheme, got \(scheme ?? "<none>")"
    case .nonLocalFileHost(let host):
      return "`video_url.url` must reference a local file, got host \(host)"
    case .relativeFileURL(let value):
      return "`video_url.url` must be an absolute file URL: \(value)"
    case .unsupportedExtension(let ext):
      return "`video_url.url` has unsupported video extension \(ext)"
    case .fileNotFound(let path):
      return "`video_url.url` file does not exist: \(path)"
    case .notRegularFile(let path):
      return "`video_url.url` must point to a regular file: \(path)"
    case .fileNotReadable(let path):
      return "`video_url.url` file is not readable: \(path)"
    case .invalidFPS:
      return "`video_url.fps` must be greater than 0"
    case .invalidMaxFrames:
      return "`video_url.max_frames` must be an integer from 1 through \(maximumVideoFrameCount)"
    }
  }
}

public struct VideoChatRouteRequest: Sendable {
  public let model: ModelDescriptor
  public let endpoint: OpenAIChatEndpoint
  public let bodyData: Data
  public let wantsStream: Bool
  public let videos: [OpenAIVideoInput]
  public let requestID: UUID?

  public init(
    model: ModelDescriptor,
    endpoint: OpenAIChatEndpoint,
    bodyData: Data,
    wantsStream: Bool,
    videos: [OpenAIVideoInput],
    requestID: UUID? = nil
  ) {
    self.model = model
    self.endpoint = endpoint
    self.bodyData = bodyData
    self.wantsStream = wantsStream
    self.videos = videos
    self.requestID = requestID
  }
}

public enum VideoChatBackendError: Error, Equatable, CustomStringConvertible {
  case notConfigured
  case modelMissingVideoSamplingFPS(modelID: String)

  public var description: String {
    switch self {
    case .notConfigured:
      return "video chat backend is not configured"
    case .modelMissingVideoSamplingFPS(let modelID):
      return
        "model \(modelID) advertises video capability but has no videoSamplingFPS; cannot sample frames"
    }
  }
}

public protocol VideoChatBackend: Sendable {
  func complete(_ request: VideoChatRouteRequest) async throws -> BackendChatResult
}

public struct NotConfiguredVideoChatBackend: VideoChatBackend {
  public init() {}

  public func complete(_ request: VideoChatRouteRequest) throws -> BackendChatResult {
    log.info(
      "video.backend_not_configured model=\(request.model.id, privacy: .public) video_count=\(request.videos.count, privacy: .public)"
    )
    throw VideoChatBackendError.notConfigured
  }
}

func effectiveSamplingFPS(modelFPS: Double, requestFPS: Double?) -> Double {
  requestFPS ?? modelFPS
}

public actor InProcessVLMVideoChatBackend: VideoChatBackend {
  private var backends: [String: MLXVLMVideoBackend] = [:]

  public init() {}

  public func complete(_ request: VideoChatRouteRequest) async throws -> BackendChatResult {
    let traceContext = videoTraceContext(request)
    let completionRequest = try makeMLXVLMVideoCompletionRequest(from: request.bodyData)
    guard !completionRequest.returnProgress || request.wantsStream else {
      throw VideoChatRequestBuildError.invalidReturnProgress
    }
    guard let modelFPS = request.model.capabilities.videoSamplingFPS else {
      throw VideoChatBackendError.modelMissingVideoSamplingFPS(modelID: request.model.id)
    }
    // Request-side `fps` overrides the model's declared rate when present.
    // The model's declared rate is the default for callers that don't pass a
    // value. Frame sampling honours `max_frames` as an upper cap regardless of
    // the chosen FPS, so a runaway frame count is bounded by the request.
    let effectiveFPS = effectiveSamplingFPS(modelFPS: modelFPS, requestFPS: completionRequest.fps)
    let allVideoURLs =
      completionRequest.videoURLs
      + completionRequest.messages.flatMap(\.videoURLs)
    BackendTrace.debug(
      phase: TracePhase.Video.requestPreFrames.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: [
        "video_count": "\(allVideoURLs.count)",
        "effective_fps": "\(effectiveFPS)",
      ]
    )
    var preSampledVideos: [UserInput.Video] = []
    preSampledVideos.reserveCapacity(allVideoURLs.count)
    var totalFrames = 0
    for url in allVideoURLs {
      let frames = try await sampledVideoFrames(
        originalURL: url,
        targetFPS: effectiveFPS,
        maxFrames: completionRequest.maxFrames
      )
      totalFrames += frames.count
      preSampledVideos.append(.frames(frames))
    }
    BackendTrace.debug(
      phase: TracePhase.Video.requestPostFrames.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: [
        "sampled_frame_count": "\(totalFrames)",
        "video_count": "\(allVideoURLs.count)",
      ]
    )
    let preparedRequest = completionRequest.replacingVideos(
      preSampledVideos,
      sampledFrameCount: totalFrames,
      sampledFPS: effectiveFPS
    )
    let backend = try backend(for: request.model)
    BackendTrace.debug(
      phase: TracePhase.Video.requestPreGenerate.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: ["stream": "\(request.wantsStream)"]
    )
    if request.wantsStream {
      let generation = try await backend.stream(preparedRequest)
      return Self.streamCompletion(
        request: request, generationEvents: generation, includeUsage: preparedRequest.includeUsage)
    }
    let completion = try await backend.complete(preparedRequest)
    if let usage = completion.usage {
      SwiftLMMetrics.addCounter(
        "lmd_tokens_total",
        usage.totalTokens,
        labels: [
          ("model_id", request.model.id),
          ("model_kind", "video"),
        ]
      )
    }
    BackendTrace.debug(
      phase: TracePhase.Video.requestPostGenerate.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: ["stream": "false"]
    )
    BackendTrace.debug(
      phase: TracePhase.Video.requestPreReturn.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: ["stream": "false"]
    )
    return .buffered(
      statusCode: 200,
      contentType: "application/json",
      body: try JSONEncoder().encode(completion)
    )
  }

  private func backend(for model: ModelDescriptor) throws -> MLXVLMVideoBackend {
    if let backend = backends[model.id] {
      return backend
    }
    let descriptor = try MLXVLMVideoModelDescriptor(descriptor: model)
    let backend = MLXVLMVideoBackend(model: descriptor)
    backends[model.id] = backend
    return backend
  }

  static func streamCompletion(
    request: VideoChatRouteRequest,
    generationEvents: AsyncThrowingStream<MLXVLMVideoGenerationEvent, Error>,
    includeUsage: Bool = true
  ) -> BackendChatResult {
    let traceContext = videoTraceContext(request)
    let modelID = request.model.id
    let envelope = VideoStreamEnvelope(model: modelID)
    let id = envelope.id
    let created = envelope.created
    let stream = AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
      let task = Task {
        var completionInfo: MLXVLMVideoCompletionInfo?
        continuation.yield(.role(id: id, created: created, model: modelID, role: "assistant"))
        do {
          for try await event in generationEvents {
            try Task.checkCancellation()
            switch event {
            case .chunk(let text):
              continuation.yield(.content(id: id, created: created, model: modelID, content: text))
            case .info(let info):
              completionInfo = info
            case let .progress(total, processed, timeMs):
              continuation.yield(
                try envelope.progress(total: total, processed: processed, timeMs: timeMs))
            }
          }
          try Task.checkCancellation()
          try envelope.finish(
            completionInfo,
            includeUsage: includeUsage,
            traceContext: traceContext,
            continuation: continuation)
          continuation.finish()
        } catch {
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { @Sendable _ in
        task.cancel()
      }
    }
    return .streaming(
      statusCode: 200,
      contentType: "text/event-stream",
      events: stream,
      appendDoneFrame: true,
      lifetimeToken: nil
    )
  }
}

// MARK: - VideoStreamEnvelope

private struct VideoStreamEnvelope {
  let model: String
  let id = "chatcmpl-\(UUID().uuidString)"
  let created = Int(Date().timeIntervalSince1970)

  func progress(total: Int, processed: Int, timeMs: Double) throws -> BackendStreamEvent {
    try chunk([
      "choices": .array([.object(["index": .int(0), "delta": .object([:])])]),
      "prompt_progress": .object([
        "total": .int(total), "cache": .int(0), "processed": .int(processed),
        "time_ms": .double(timeMs),
      ]),
    ])
  }

  private func chunk(_ payload: [String: JSONValue]) throws -> BackendStreamEvent {
    var fields = payload
    fields["id"] = .string(id)
    fields["created"] = .int(created)
    fields["model"] = .string(model)
    fields["object"] = .string("chat.completion.chunk")
    var bytes = Data("data: ".utf8)
    bytes.append(try JSONEncoder().encode(fields))
    bytes.append(contentsOf: "\n\n".utf8)
    return .rawBytes(bytes)
  }

  func finish(
    _ completionInfo: MLXVLMVideoCompletionInfo?,
    includeUsage: Bool,
    traceContext: TraceContext,
    continuation: AsyncThrowingStream<BackendStreamEvent, Error>.Continuation
  ) throws {
    var extras = ["stream": "true"]
    if let completionInfo {
      extras["completion_tokens"] = "\(completionInfo.generationTokenCount)"
      extras["prompt_tokens"] = "\(completionInfo.promptTokenCount)"
    }
    BackendTrace.debug(
      phase: TracePhase.Video.requestPostGenerate.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: extras
    )
    let usage = completionInfo.map { info in
      BackendUsage(
        promptTokens: info.promptTokenCount,
        completionTokens: info.generationTokenCount,
        totalTokens: info.promptTokenCount + info.generationTokenCount
      )
    }
    if let usage {
      SwiftLMMetrics.addCounter(
        "lmd_tokens_total",
        usage.totalTokens,
        labels: [
          ("model_id", model),
          ("model_kind", "video"),
        ]
      )
    }
    var choice: [String: JSONValue] = [
      "index": .int(0), "delta": .object([:]),
      "finish_reason": .string(completionInfo?.finishReason ?? "stop"),
    ]
    choice["stop_sequence"] = completionInfo?.stopSequence.map(JSONValue.string)
    var fields: [String: JSONValue] = ["choices": .array([.object(choice)])]
    fields["timings"] = completionInfo.map { .object($0.timings) }
    if includeUsage, let usage {
      fields["usage"] = .object([
        "prompt_tokens": .int(usage.promptTokens),
        "completion_tokens": .int(usage.completionTokens),
        "total_tokens": .int(usage.totalTokens),
      ])
    }
    continuation.yield(try chunk(fields))
    BackendTrace.debug(
      phase: TracePhase.Video.requestPreReturn.rawValue,
      context: traceContext,
      snapshot: .current(),
      extras: extras
    )
  }
}

private func videoTraceContext(_ request: VideoChatRouteRequest) -> TraceContext {
  TraceContext(
    modelID: request.model.id,
    modelKind: .video,
    requestID: request.requestID
  )
}

public enum VideoChatRequestBuildError: Error, Equatable, CustomStringConvertible {
  case invalidAudio
  case invalidIgnoreEOS
  case invalidJSON
  case invalidMaxTokens
  case invalidMessage
  case invalidReturnProgress
  case invalidSampling(String)
  case invalidStop
  case invalidStreamOptions
  case invalidTemperature
  case missingMessages
  case noVideoContent
  case unsupportedContent
  case unsupportedImage
  case unsupportedRole(String)

  public var description: String {
    switch self {
    case .invalidAudio:
      return "Provide Base64 WAV audio in a user message."
    case .unsupportedImage:
      return "Send still images and videos in separate requests."
    case .invalidIgnoreEOS:
      return "Set ignore_eos to true or false."
    case .invalidJSON:
      return "video chat request body must be valid JSON"
    case .missingMessages:
      return "video chat request must include a messages array"
    case .invalidMessage:
      return "video chat messages must be JSON objects"
    case .unsupportedRole(let role):
      return "video chat message role is not supported: \(role)"
    case .unsupportedContent:
      return "video chat message content must be a string or content-part array"
    case .noVideoContent:
      return "video chat request must include at least one video_url content part"
    case .invalidMaxTokens:
      return "video chat request max_tokens must be an integer greater than 0"
    case .invalidReturnProgress:
      return "Use a boolean return_progress and set stream to true when requesting progress."
    case .invalidSampling(let message):
      return "Invalid video sampling options. \(message)"
    case .invalidStop:
      return "Use up to four nonempty stop strings of at most 16384 characters each."
    case .invalidStreamOptions:
      return "Use a stream_options object and set include_usage to true or false."
    case .invalidTemperature:
      return "Use a video chat temperature between 0 and 2."
    }
  }
}

public func makeMLXVLMVideoCompletionRequest(from bodyData: Data) throws
  -> MLXVLMVideoCompletionRequest
{
  guard let json = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any] else {
    throw VideoChatRequestBuildError.invalidJSON
  }
  guard let messages = json["messages"] as? [[String: Any]] else {
    throw VideoChatRequestBuildError.missingMessages
  }

  var videoMessages: [MLXVLMVideoMessage] = []
  videoMessages.reserveCapacity(messages.count)
  var videos: [OpenAIVideoInput] = []

  for message in messages {
    guard let roleName = message["role"] as? String else {
      throw VideoChatRequestBuildError.invalidMessage
    }
    let role = try videoMessageRole(roleName)
    let content = try videoMessageContent(message["content"])
    videos.append(contentsOf: content.videos)
    videoMessages.append(try content.message(role: role))
  }

  guard !videos.isEmpty else {
    throw VideoChatRequestBuildError.noVideoContent
  }

  func flag(_ key: String, error: VideoChatRequestBuildError) throws -> Bool {
    guard let raw = json[key] else { return false }
    guard isJSONBoolean(raw), let enabled = raw as? Bool else {
      throw error
    }
    return enabled
  }
  let ignoreEOS = try flag("ignore_eos", error: .invalidIgnoreEOS)
  let returnProgress = try flag("return_progress", error: .invalidReturnProgress)
  if try returnProgress && !flag("stream", error: .invalidReturnProgress) {
    throw VideoChatRequestBuildError.invalidReturnProgress
  }
  let stops: [String]
  switch json["stop"] {
  case nil, is NSNull: stops = []
  case let value as String: stops = [value]
  case let values as [String]: stops = values
  default: throw VideoChatRequestBuildError.invalidStop
  }
  guard MLXVLMVideoCompletionRequest.validStops(stops) else {
    throw VideoChatRequestBuildError.invalidStop
  }

  let options = try VideoSampling.decode(bodyData)
  return MLXVLMVideoCompletionRequest(
    messages: videoMessages,
    fps: videos.compactMap(\.fps).first,
    maxFrames: videos.compactMap(\.maxFrames).first,
    maxTokens: try parseMaxTokens(json["max_tokens"]) ?? 512,
    ignoreEOS: ignoreEOS,
    returnProgress: returnProgress,
    includeUsage: options.includeUsage,
    stopSequences: stops,
    sampling: options.sampling
  )
}

// MARK: - VideoSampling

private struct VideoSampling: Decodable {
  private enum Key: String, CodingKey {
    case includeUsage
    case streamOptions
  }

  let includeUsage: Bool
  let checked: AdapterSampling.Fields

  init(from decoder: Decoder) throws {
    do {
      let root = try decoder.container(keyedBy: Key.self)
      if root.contains(.streamOptions), try !root.decodeNil(forKey: .streamOptions) {
        let options = try root.nestedContainer(keyedBy: Key.self, forKey: .streamOptions)
        includeUsage = try options.decodeIfPresent(Bool.self, forKey: .includeUsage) ?? true
      } else {
        includeUsage = true
      }
    } catch {
      throw VideoChatRequestBuildError.invalidStreamOptions
    }
    var fields = try AdapterSampling.messageFields(from: decoder)
    var values: AdapterSampling.Fields = [:]
    if let temperature = fields.removeValue(forKey: "temperature") {
      do {
        try AdapterSampling.apply(["temperature": temperature], to: &values)
      } catch {
        throw VideoChatRequestBuildError.invalidTemperature
      }
    }
    try AdapterSampling.apply(fields, to: &values)
    checked = values
  }

  static func decode(_ data: Data) throws
    -> (sampling: MLXVLMVideoCompletionRequest.Sampling, includeUsage: Bool)
  {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    do {
      let options = try decoder.decode(Self.self, from: data)
      // Decode only validated options. Video URLs and prompts stay in the original request.
      let sampling = try decoder.decode(
        MLXVLMVideoCompletionRequest.Sampling.self, from: JSONEncoder().encode(options.checked))
      return (sampling, options.includeUsage)
    } catch let error as VideoChatRequestBuildError {
      throw error
    } catch let error as AnthropicMessages.Invalid {
      throw VideoChatRequestBuildError.invalidSampling(error.localizedDescription)
    } catch {
      throw VideoChatRequestBuildError.invalidSampling("Use representable numeric values.")
    }
  }
}

public func inspectOpenAIVideoInputs(in json: [String: Any]) throws -> OpenAIVideoInspection {
  guard let messages = json["messages"] as? [[String: Any]] else {
    return OpenAIVideoInspection(videos: [])
  }

  var videos: [OpenAIVideoInput] = []
  var containsAudio = false
  for message in messages {
    guard let contentParts = message["content"] as? [[String: Any]] else {
      continue
    }
    for contentPart in contentParts {
      if contentPart["type"] as? String == "input_audio" { containsAudio = true }
      guard (contentPart["type"] as? String) == "video_url" else {
        continue
      }
      let video = try parseOpenAIVideoContentPart(contentPart)
      videos.append(video)
    }
  }

  return OpenAIVideoInspection(videos: videos, containsAudio: containsAudio)
}

private struct ParsedVideoMessageContent {
  let text: String
  let videos: [OpenAIVideoInput]
  var wavData: [Data] = []

  func message(role: MLXVLMVideoMessage.Role) throws -> MLXVLMVideoMessage {
    guard role == .user || wavData.isEmpty else {
      throw VideoChatRequestBuildError.invalidAudio
    }
    return MLXVLMVideoMessage(
      role: role, content: text, videoURLs: videos.map(\.fileURL), wavData: wavData)
  }
}

private func videoWAV(_ audio: [String: String]?) throws -> Data {
  let riffHeaderBytes = 8
  guard let audio, audio["format"] == "wav", let encoded = audio["data"],
    let data = Data(base64Encoded: String(encoded.trimmingPrefix("data:audio/wav;base64,"))),
    data.starts(with: "RIFF".utf8), data.dropFirst(riffHeaderBytes).starts(with: "WAVE".utf8)
  else { throw VideoChatRequestBuildError.invalidAudio }
  return data
}

private func videoMessageRole(_ roleName: String) throws -> MLXVLMVideoMessage.Role {
  switch roleName {
  case "system", "developer":
    return .system
  case "user":
    return .user
  case "assistant":
    return .assistant
  default:
    throw VideoChatRequestBuildError.unsupportedRole(roleName)
  }
}

private func videoMessageContent(_ rawContent: Any?) throws -> ParsedVideoMessageContent {
  if let text = rawContent as? String {
    return ParsedVideoMessageContent(text: text, videos: [])
  }
  guard let contentParts = rawContent as? [[String: Any]] else {
    throw VideoChatRequestBuildError.unsupportedContent
  }

  var textParts: [String] = []
  var wavData: [Data] = []
  var videos: [OpenAIVideoInput] = []
  for contentPart in contentParts {
    switch contentPart["type"] as? String {
    case "text":
      if let text = contentPart["text"] as? String {
        textParts.append(text)
      }
    case "image_url", "input_image":
      throw VideoChatRequestBuildError.unsupportedImage
    case "input_audio":
      wavData.append(try videoWAV(contentPart["input_audio"] as? [String: String]))
    case "video_url":
      videos.append(try parseOpenAIVideoContentPart(contentPart))
    default:
      continue
    }
  }

  return ParsedVideoMessageContent(
    text: textParts.joined(separator: "\n"),
    videos: videos,
    wavData: wavData
  )
}

private func parseOpenAIVideoContentPart(_ contentPart: [String: Any]) throws -> OpenAIVideoInput {
  guard let videoURL = contentPart["video_url"] as? [String: Any] else {
    throw OpenAIVideoParseError.videoURLObjectMissing
  }
  guard let urlString = videoURL["url"] as? String else {
    throw OpenAIVideoParseError.videoURLMissing
  }

  let fps = try parseFPS(videoURL["fps"])
  let maxFrames = try parseMaxFrames(videoURL["max_frames"])
  let validatedURL = try validateVideoFileURL(urlString)

  return OpenAIVideoInput(
    url: validatedURL.originalURL,
    fileURL: validatedURL.fileURL,
    fps: fps,
    maxFrames: maxFrames
  )
}

private func parseFPS(_ rawValue: Any?) throws -> Double? {
  guard let rawValue else {
    return nil
  }
  guard !isJSONBoolean(rawValue) else {
    throw OpenAIVideoParseError.invalidFPS
  }
  guard let value = doubleValue(rawValue) else {
    throw OpenAIVideoParseError.invalidFPS
  }
  guard value > 0 else {
    throw OpenAIVideoParseError.invalidFPS
  }
  return value
}

private func parseMaxFrames(_ rawValue: Any?) throws -> Int? {
  guard let rawValue else {
    return nil
  }
  guard !isJSONBoolean(rawValue) else {
    throw OpenAIVideoParseError.invalidMaxFrames
  }
  guard let frameCount = intValue(rawValue) else {
    throw OpenAIVideoParseError.invalidMaxFrames
  }
  guard frameCount > 0, frameCount <= maximumVideoFrameCount else {
    throw OpenAIVideoParseError.invalidMaxFrames
  }
  return frameCount
}

private func intValue(_ rawValue: Any?) -> Int? {
  guard let value = doubleValue(rawValue) else {
    return nil
  }
  return Int(exactly: value)
}

private func doubleValue(_ rawValue: Any?) -> Double? {
  guard let rawValue, !isJSONBoolean(rawValue) else {
    return nil
  }
  if let number = rawValue as? NSNumber {
    return number.doubleValue
  }
  if let int = rawValue as? Int {
    return Double(int)
  }
  if let double = rawValue as? Double {
    return double
  }
  if let float = rawValue as? Float {
    return Double(float)
  }
  return nil
}

private func isJSONBoolean(_ rawValue: Any) -> Bool {
  guard let number = rawValue as? NSNumber else {
    return rawValue is Bool
  }
  return CFGetTypeID(number) == CFBooleanGetTypeID()
}

private func parseMaxTokens(_ rawValue: Any?) throws -> Int? {
  guard let rawValue else {
    return nil
  }
  guard let value = intValue(rawValue), value > 0 else {
    throw VideoChatRequestBuildError.invalidMaxTokens
  }
  return value
}

private func validateVideoFileURL(_ urlString: String) throws -> ValidatedVideoURL {
  guard let parsedURL = URL(string: urlString) else {
    throw OpenAIVideoParseError.malformedURL(urlString)
  }
  guard parsedURL.scheme == "file", parsedURL.isFileURL else {
    throw OpenAIVideoParseError.unsupportedURLScheme(parsedURL.scheme)
  }
  if let host = parsedURL.host, !host.isEmpty, host != "localhost" {
    throw OpenAIVideoParseError.nonLocalFileHost(host)
  }
  guard parsedURL.path.hasPrefix("/") else {
    throw OpenAIVideoParseError.relativeFileURL(urlString)
  }

  let fileURL = URL(fileURLWithPath: parsedURL.path).standardizedFileURL
  let path = fileURL.path
  let fileExtension = fileURL.pathExtension.lowercased()
  guard allowedVideoExtensions.contains(fileExtension) else {
    throw OpenAIVideoParseError.unsupportedExtension(fileExtension)
  }

  let fileManager = FileManager.default
  var isDirectory: ObjCBool = false
  guard fileManager.fileExists(atPath: path, isDirectory: &isDirectory) else {
    throw OpenAIVideoParseError.fileNotFound(path)
  }
  guard !isDirectory.boolValue else {
    throw OpenAIVideoParseError.notRegularFile(path)
  }
  let resourceValues = try? fileURL.resourceValues(forKeys: [.isRegularFileKey])
  guard resourceValues?.isRegularFile == true else {
    throw OpenAIVideoParseError.notRegularFile(path)
  }
  guard fileManager.isReadableFile(atPath: path) else {
    throw OpenAIVideoParseError.fileNotReadable(path)
  }

  return ValidatedVideoURL(originalURL: parsedURL, fileURL: fileURL)
}
