//
//  HostArguments.swift
//  lmd-model-host
//
//  Parses the broker-supplied argv for a model host child. The spawn token is
//  NOT here: it arrives on stdin, a private parent-to-child pipe.
//

import Foundation
import SwiftLMCore
import SwiftLMEmbed
import SwiftLMHostProtocol

struct HostArguments: Equatable {
  let modelPath: String
  let kind: BackendKind
  let hostService: String
  /// Absolute path to the SwiftLM binary. Required only for chat hosts.
  let swiftLMBinaryPath: String?
  /// Optional file path where SwiftLM child stdout and stderr are appended.
  let swiftLMLogPath: String?
  /// Optional context length forwarded to the SwiftLM child for chat hosts.
  let contextLength: Int?
  let promptLimit: Int?
  let chatOptions: ChatLoadOptions?
  /// Frame rate the model's preprocessor expects when given pre-sampled video
  /// frames. The broker knows this from the model descriptor's capabilities and
  /// passes it so the video host samples at the same rate the in-process backend
  /// did. nil for non-video kinds or a video model with no detected rate.
  let videoSamplingFPS: Double?
  let mlxCacheLimitBytes: Int?
  let embedSlotBudget: Int?
  let embedMaxRows: Int?
  let embedPriorityMaxInputs: Int?
  let embedPriorityMaxTokens: Int?
  let embedSliceMaxTokens: Int?
  /// The priority-lane switch carried by `--embed-priority-lane`. A host
  /// launched without the flag runs with the fallback (lane enabled), the same
  /// value the broker sends by default, so absence and default agree.
  let embedPriorityLane: Bool
  let embedMaxForwards: Int?

  /// Parse the required host fields plus optional chat, video, and embedding
  /// tuning flags. Returns nil when any required field is missing or the kind is
  /// unrecognized.
  static func parse(_ argv: [String]) -> HostArguments? {
    let pairLength = 2
    guard argv.count.isMultiple(of: pairLength) else { return nil }
    var options: [String: String] = [:]
    for index in stride(from: 0, to: argv.count, by: pairLength) {
      options[argv[index]] = argv[index + 1]
    }
    guard let model = options["--model"], let kindName = options["--kind"],
      let parsedKind = BackendKind(rawValue: kindName), let service = options["--host-service"]
    else { return nil }
    var chat: ChatLoadOptions?
    if let raw = options["--chat-options"] {
      guard parsedKind == .chat else { return nil }
      do {
        chat = try JSONDecoder().decode(ChatLoadOptions.self, from: Data(raw.utf8))
      } catch {
        return nil
      }
    }
    var parsedLimit: Int?
    if let raw = options["--max-prompt-tokens"] {
      guard parsedKind == .chat, let limit = Int(raw), limit > 0 else { return nil }
      parsedLimit = limit
    }
    return HostArguments(
      modelPath: model,
      kind: parsedKind,
      hostService: service,
      swiftLMBinaryPath: options["--swiftlm-binary"],
      swiftLMLogPath: options["--swiftlm-log-path"],
      contextLength: options["--context-length"].flatMap(Int.init),
      promptLimit: parsedLimit,
      chatOptions: chat,
      videoSamplingFPS: options["--video-sampling-fps"].flatMap(Double.init),
      mlxCacheLimitBytes: options["--mlx-cache-limit-bytes"].flatMap(Int.init),
      embedSlotBudget: options["--embed-slot-budget"].flatMap(Int.init),
      embedMaxRows: options["--embed-max-rows"].flatMap(Int.init),
      embedPriorityMaxInputs: options["--embed-priority-max-inputs"].flatMap(Int.init),
      embedPriorityMaxTokens: options["--embed-priority-max-tokens"].flatMap(Int.init),
      embedSliceMaxTokens: options["--embed-slice-max-tokens"].flatMap(Int.init),
      embedPriorityLane: options["--embed-priority-lane"].map { $0 == "1" }
        ?? EmbeddingRuntimeTuning.fallback.priorityLaneEnabled,
      embedMaxForwards: options["--embed-max-forwards"].flatMap(Int.init)
    )
  }

  /// The tuning the embedding backend and queue consume. Fallback values cover
  /// a host launched without tuning flags (tests, manual runs).
  func embeddingRuntimeTuning() -> EmbeddingRuntimeTuning {
    EmbeddingRuntimeTuning(
      slotBudget: embedSlotBudget ?? EmbeddingRuntimeTuning.fallback.slotBudget,
      maxRows: embedMaxRows ?? EmbeddingRuntimeTuning.fallback.maxRows,
      priorityMaxInputs: embedPriorityMaxInputs
        ?? EmbeddingRuntimeTuning.fallback.priorityMaxInputs,
      priorityMaxTokens: embedPriorityMaxTokens
        ?? EmbeddingRuntimeTuning.fallback.priorityMaxTokens,
      sliceMaxTokens: embedSliceMaxTokens
        ?? EmbeddingRuntimeTuning.fallback.sliceMaxTokens,
      priorityLaneEnabled: embedPriorityLane,
      maxConcurrentForwards: embedMaxForwards
        ?? EmbeddingRuntimeTuning.fallback.maxConcurrentForwards
    )
  }
}
