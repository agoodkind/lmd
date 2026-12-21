//
//  ModelDescriptor.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Foundation

// MARK: - ModelKind

/// High level model capability for routing and HTTP validation.
public enum ModelKind: String, Sendable, Codable {
  /// Generative chat model served by a SwiftLM subprocess.
  case chat
  /// The embedding host serves text and supported media.
  case embedding

  public static func qwen2CodeEmbedding(
    architectures: [String],
    dimensions: [Int],
    promptNames: [String],
    taskNames: [String]
  ) -> Bool {
    architectures == ["Qwen2ForCausalLM"]
      && !dimensions.isEmpty && dimensions.allSatisfy { $0 > 0 }
      && promptNames.contains("query") && promptNames.contains("passage")
      && taskNames.contains("nl2code")
  }

  // Qwen3-VL chat, reranking and embedding checkpoints use the same architecture.
  // Match the embedding repository name, including Hugging Face cache snapshots.
  public static func qwen3VLEmbedding(directory: String, architectures: [String]) -> Bool {
    guard architectures == ["Qwen3VLForConditionalGeneration"] else { return false }
    let folder = URL(fileURLWithPath: directory)
    let parent = folder.deletingLastPathComponent()
    let name: String
    if parent.lastPathComponent == "snapshots" {
      let repo = parent.deletingLastPathComponent().lastPathComponent
      name = repo.components(separatedBy: "--").last ?? repo
    } else {
      name = folder.lastPathComponent
    }
    return name.localizedCaseInsensitiveContains("embed")
      && !name.localizedCaseInsensitiveContains("rerank")
  }
}

// MARK: - ModelCapabilities

/// Modalities advertised by a model, independent from routing kind.
public struct ModelCapabilities: Hashable, Sendable, Codable {
  public let text: Bool
  public let vision: Bool
  public let video: Bool
  public let audio: Bool
  /// Frame rate the model's preprocessor expects when the caller supplies
  /// pre-sampled video frames. The video route consults this value to size
  /// the [VideoFrame] array it passes to the backend. `nil` for non-video
  /// models or video-capable models with no detected sampling rate.
  public let videoSamplingFPS: Double?

  public init(
    text: Bool = true,
    vision: Bool = false,
    video: Bool = false,
    audio: Bool = false,
    videoSamplingFPS: Double? = nil
  ) {
    self.text = text
    self.vision = vision
    self.video = video
    self.audio = audio
    self.videoSamplingFPS = videoSamplingFPS
  }

  public init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    text = try values.decode(Bool.self, forKey: .text)
    vision = try values.decode(Bool.self, forKey: .vision)
    video = try values.decode(Bool.self, forKey: .video)
    // Older brokers omit the audio capability.
    audio = try values.decodeIfPresent(Bool.self, forKey: .audio) ?? false
    videoSamplingFPS = try values.decodeIfPresent(Double.self, forKey: .videoSamplingFPS)
  }

  enum CodingKeys: String, CodingKey {
    case text
    case vision
    case video
    case audio
    case videoSamplingFPS = "video_sampling_fps"
  }

  public static let textOnly = ModelCapabilities()
}

// MARK: - ModelDescriptor

/// A single MLX model discovered on disk.
///
/// The catalog walks roots and yields one descriptor per model. Larger
/// per model metadata (ctx size, quant type, family) comes from parsing
/// the model's own `config.json` lazily.
public struct ModelDescriptor: Hashable, Sendable {
  /// Stable identifier used in API requests. The full disk path today.
  public let id: String
  /// Human readable short name (last path component).
  public let displayName: String
  /// Absolute path to the model directory.
  public let path: String
  /// Total bytes consumed on disk. 0 means "not measured".
  public let sizeBytes: Int64
  /// HuggingFace style `publisher/name` slug, if derivable.
  public let slug: String?
  /// Whether this model is routed to chat (SwiftLM) or embeddings (MLX).
  public let kind: ModelKind
  /// Modalities the model advertises through structured metadata.
  public private(set) var capabilities: ModelCapabilities
  package var checkpointRevision: String?

  public init(
    id: String,
    displayName: String,
    path: String,
    sizeBytes: Int64 = 0,
    slug: String? = nil,
    kind: ModelKind = .chat,
    capabilities: ModelCapabilities = .textOnly
  ) {
    self.id = id
    self.displayName = displayName
    self.path = path
    self.sizeBytes = sizeBytes
    self.slug = slug
    self.kind = kind
    self.capabilities = capabilities
  }

  public func loaded(with options: ChatLoadOptions?) -> Self {
    guard options?.loadsTextOnly == true else { return self }
    var loaded = self
    loaded.capabilities = .textOnly
    return loaded
  }
}
