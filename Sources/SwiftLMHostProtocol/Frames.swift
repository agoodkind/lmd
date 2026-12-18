//
//  Frames.swift
//  SwiftLMHostProtocol
//
//  Wire types shared by the broker (lmd-serve) and the model host
//  (lmd-model-host) over the broker's `io.goodkind.lmd.host` Mach service.
//  Pure Codable. No platform or MLX dependencies so both ends link it cheaply.
//

import Foundation

/// The kind of work a model host process serves. Mirrors the routing kinds
/// the broker already distinguishes.
public enum BackendKind: String, Codable, Sendable {
  case chat
  case embedding
  case video
}

/// Battery throttle level on the wire. Mirrors `SwiftLMCore.PowerThrottleLevel`
/// without depending on it, so this module stays free of MLX and SwiftLMCore.
/// The broker maps `PowerThrottleLevel` to this before sending; the host maps it
/// back when applying it to its in-process backend.
public enum ThrottleLevel: String, Codable, Sendable, Equatable {
  case none
  case mild
  case hard
}

/// A broker-to-host control message that is not request work. Carried in
/// `HostInbound.control` so the host can act on it out of band from serving.
public enum HostControl: Codable, Sendable, Equatable {
  /// Apply a battery throttle level to the host's in-process backend so it can
  /// shrink its GPU cache, matching the in-process router behavior.
  case applyPowerThrottle(ThrottleLevel)
  /// Stop the text or video chat request with this ID.
  case cancel(UUID)
}

/// Everything the broker sends a host over its bound session: either request
/// work or an out-of-band control message. The host decodes this single
/// envelope and routes by case.
public enum HostInbound: Codable, Sendable, Equatable {
  case request(BackendRequest)
  case control(HostControl)
}

// MARK: - PromptCacheAction

public enum PromptCacheAction: String, Codable, Sendable {
  case clear = "DELETE"
  case inspect = "GET"
}

/// One unit of work the broker sends to a model host over its bound session.
public struct BackendRequest: Codable, Sendable, Equatable {
  public let requestID: UUID
  public let kind: BackendKind
  /// The exact OpenAI JSON body the external client sent, forwarded verbatim.
  public let openAIBody: Data
  public let stream: Bool
  /// The OpenAI endpoint path for chat and reranking requests.
  public let endpointPath: String?
  public let cacheAction: PromptCacheAction?
  public let clusterPrompts: [[Int32]]?
  /// Broker-supplied HTTP headers to preserve when the host proxies a chat
  /// request to the child SwiftLM server. Empty for non-chat requests.
  public let headers: [String: String]

  public init(
    requestID: UUID,
    kind: BackendKind,
    openAIBody: Data,
    stream: Bool,
    endpointPath: String? = nil,
    cacheAction: PromptCacheAction? = nil,
    clusterPrompts: [[Int32]]? = nil,
    headers: [String: String] = [:]
  ) {
    self.requestID = requestID
    self.kind = kind
    self.openAIBody = openAIBody
    self.stream = stream
    self.endpointPath = endpointPath
    self.cacheAction = cacheAction
    self.clusterPrompts = clusterPrompts
    self.headers = headers
  }
}

/// One frame a model host sends back to the broker. A request's frames are
/// correlated by `requestID`; lifecycle frames (`hello`, `ready`, `stats`,
/// `metricsSnapshot`) carry no request id.
public enum BackendFrame: Codable, Sendable, Equatable {
  /// One streamed output chunk (an OpenAI SSE line for chat and video).
  case chunk(requestID: UUID, data: Data)
  /// Terminal success for one request.
  case done(requestID: UUID)
  /// Terminal failure for one request.
  case failed(requestID: UUID, message: String)
  /// The broker identifies each new host session by the token it wrote to the child’s stdin.
  case hello(spawnToken: String)
  /// Row-major Float32 matrices with a shared width and one row count per item.
  case matrices(requestID: UUID, dims: Int, rows: [Int], payload: Data)
  /// A SwiftLMMetrics JSON snapshot pushed on a fixed interval.
  case metricsSnapshot(Data)
  /// The model is resident and the host is ready to serve requests.
  case ready
  /// HTTP response metadata before body chunks follow.
  case responseStarted(requestID: UUID, statusCode: Int, contentType: String)
  /// Live memory footprint of this host process.
  case stats(
    rssBytes: Int64, gpuActiveBytes: Int64, gpuCacheBytes: Int64,
    allocator: BackendStats.Allocator? = nil)
  /// Token accounting for one request.
  case usage(requestID: UUID, promptTokens: Int, completionTokens: Int)
  /// Embedding vectors as a contiguous little-endian Float32 blob. The vector
  /// count is `payload.count / 4 / dims`.
  case vectors(requestID: UUID, dims: Int, payload: Data)
}

// MARK: - BackendReasoning

/// The loaded chat template determines which reasoning efforts it accepts.
public struct BackendReasoning: Codable, Equatable, Sendable {
  public struct Thinking: RawRepresentable, Codable, Equatable, Sendable {
    public let rawValue: Bool

    public init(rawValue: Bool) {
      self.rawValue = rawValue
    }

    public init(from decoder: Decoder) throws {
      rawValue = try decoder.singleValueContainer().decode(Bool.self)
    }

    public func encode(to encoder: Encoder) throws {
      var value = encoder.singleValueContainer()
      try value.encode(rawValue)
    }
  }

  public let efforts: [String]
  public let defaultEffort: String?
  public let aliases: [String: String]
  public let forcedEffort: String?
  public let thinks: Thinking?

  public init(
    efforts: [String],
    defaultEffort: String? = nil,
    aliases: [String: String] = [:],
    forcedEffort: String? = nil,
    thinks: Thinking? = nil
  ) {
    self.efforts = efforts
    self.defaultEffort = defaultEffort
    self.aliases = aliases
    self.forcedEffort = forcedEffort
    self.thinks = thinks
  }

  enum CodingKeys: String, CodingKey {
    case aliases
    case defaultEffort = "default"
    case efforts
    case forcedEffort = "forced"
    case thinks
  }
}

// MARK: - BackendStats

/// The most recent memory figures a host reported. Broker-side mirror of the
/// `stats` frame for the router's eviction logic.
public struct BackendStats: Codable, Sendable, Equatable {
  public let rssBytes: Int64
  public let gpuActiveBytes: Int64
  public let gpuCacheBytes: Int64

  public let allocator: Allocator?

  public var reasoning: BackendReasoning? { allocator?.reasoning }

  public struct Allocator: Codable, Sendable, Equatable {
    public let peakBytes: Int64
    public let loadPeakBytes: Int64?
    public let limitBytes: Int64
    public let sampledAt: Date
    public let reasoning: BackendReasoning?

    public init(
      peakBytes: Int64,
      loadPeakBytes: Int64?,
      limitBytes: Int64,
      sampledAt: Date = Date(),
      reasoning: BackendReasoning? = nil
    ) {
      self.peakBytes = peakBytes
      self.loadPeakBytes = loadPeakBytes
      self.limitBytes = limitBytes
      self.sampledAt = sampledAt
      self.reasoning = reasoning
    }

    enum CodingKeys: String, CodingKey {
      case limitBytes = "limit_bytes"
      case loadPeakBytes = "load_peak_bytes"
      case peakBytes = "peak_bytes"
      case reasoning
      case sampledAt = "sampled_at"
    }
  }

  enum CodingKeys: String, CodingKey {
    case allocator
    case gpuActiveBytes = "gpu_active_bytes"
    case gpuCacheBytes = "gpu_cache_bytes"
    case rssBytes = "rss_bytes"
  }

  public init(
    rssBytes: Int64, gpuActiveBytes: Int64, gpuCacheBytes: Int64, allocator: Allocator? = nil
  ) {
    self.rssBytes = rssBytes
    self.gpuActiveBytes = gpuActiveBytes
    self.gpuCacheBytes = gpuCacheBytes
    self.allocator = allocator
  }

  public var frame: BackendFrame {
    .stats(
      rssBytes: rssBytes,
      gpuActiveBytes: gpuActiveBytes,
      gpuCacheBytes: gpuCacheBytes,
      allocator: allocator)
  }

  /// Metal buffers can contribute to RSS on unified memory. Count the larger reading once.
  public var footprintBytes: Int64 {
    let active = max(0, gpuActiveBytes)
    let cached = min(max(0, gpuCacheBytes), Int64.max - active)
    return max(rssBytes, active + cached)
  }
}
