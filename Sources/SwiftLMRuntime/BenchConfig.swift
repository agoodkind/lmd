//
//  BenchConfig.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//
//  Declarative configuration for a benchmark run. A `BenchConfig` describes
//  everything the orchestrator needs: which models to exercise, which
//  prompts to feed each model, where to write the results, and how to
//  gate resource usage. The initial format is a Swift struct; a TOML
//  decoder is a planned follow-up so users can drop new `.toml` files
//  without recompiling.
//

import AppLogger
import Foundation
import SwiftLMCore

private let log = AppLogger.logger(category: "BenchConfig")

// MARK: - Test variant

/// One named test variant. Each variant is a bucket of prompt files that
/// share the same harness (max input bytes, max output tokens, thinking flag).
///
/// Example: `review` variant uses the `review-*.txt` prompts with strict
/// JSON response-format; `chat` variant uses `chat-*.txt` free-form.
public struct BenchVariant: Sendable, Equatable, Codable {
  public static let defaultMaxInputBytes = 300_000
  public static let defaultMaxTokens = 8_192

  /// Omit the policy to inherit the model profile's end-of-sequence behavior.
  public enum EndToken: Codable, Sendable {
    case ignore
    case stop

    public init(from decoder: Decoder) throws {
      self = try decoder.singleValueContainer().decode(Bool.self) ? .ignore : .stop
    }

    public func encode(to encoder: Encoder) throws {
      var value = encoder.singleValueContainer()
      try value.encode(self == .ignore)
    }
  }

  /// Short identifier used in the result filenames.
  public let name: String
  /// Glob applied under `promptsDir` to pick prompts. `review-*.txt`, etc.
  public let promptGlob: String
  /// Max input bytes passed to the model. Longer inputs get truncated.
  public let maxInputBytes: Int
  /// Max generation tokens the server may emit.
  public let maxTokens: Int
  /// Enable SwiftLM's `--thinking` flag for this variant.
  public let thinking: Bool
  public let endToken: EndToken?
  public let promptCache: PromptCache?

  public enum PromptCache: Codable, Sendable {
    case cold
    case reuse

    public init(from decoder: Decoder) throws {
      self = try decoder.singleValueContainer().decode(Bool.self) ? .cold : .reuse
    }

    public func encode(to encoder: Encoder) throws {
      var value = encoder.singleValueContainer()
      try value.encode(self == .cold)
    }
  }

  public let temperature: Double?
  public let topP: Double?
  public let topK: Int?
  public let seed: Int?
  public let greedy: Greedy?

  public enum Greedy: Codable, Sendable {
    case normalized
    case raw

    public init(from decoder: Decoder) throws {
      self = try decoder.singleValueContainer().decode(Bool.self) ? .normalized : .raw
    }

    public func encode(to encoder: Encoder) throws {
      var value = encoder.singleValueContainer()
      try value.encode(self == .normalized)
    }
  }

  enum CodingKeys: String, CodingKey {
    case name, promptGlob, maxInputBytes, maxTokens, thinking, temperature, topP, topK, seed
    case endToken = "ignoreEos"
    case promptCache = "coldPromptCache"
    case greedy = "normalizeGreedy"
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    try self.init(
      name: fields.decode(String.self, forKey: .name),
      promptGlob: fields.decode(String.self, forKey: .promptGlob),
      maxInputBytes: fields.decodeIfPresent(Int.self, forKey: .maxInputBytes)
        ?? Self.defaultMaxInputBytes,
      maxTokens: fields.decodeIfPresent(Int.self, forKey: .maxTokens) ?? Self.defaultMaxTokens,
      thinking: fields.decodeIfPresent(Bool.self, forKey: .thinking) ?? false,
      endToken: fields.decodeIfPresent(EndToken.self, forKey: .endToken),
      promptCache: fields.decodeIfPresent(PromptCache.self, forKey: .promptCache),
      temperature: fields.decodeIfPresent(Double.self, forKey: .temperature),
      topP: fields.decodeIfPresent(Double.self, forKey: .topP),
      topK: fields.decodeIfPresent(Int.self, forKey: .topK),
      seed: fields.decodeIfPresent(Int.self, forKey: .seed),
      greedy: fields.decodeIfPresent(Greedy.self, forKey: .greedy)
    )
  }

  public init(
    name: String,
    promptGlob: String,
    maxInputBytes: Int = BenchVariant.defaultMaxInputBytes,
    maxTokens: Int = BenchVariant.defaultMaxTokens,
    thinking: Bool = false,
    endToken: EndToken? = nil,
    promptCache: PromptCache? = nil,
    temperature: Double? = nil,
    topP: Double? = nil,
    topK: Int? = nil,
    seed: Int? = nil,
    greedy: Greedy? = nil
  ) {
    self.name = name
    self.promptGlob = promptGlob
    self.maxInputBytes = maxInputBytes
    self.maxTokens = maxTokens
    self.thinking = thinking
    self.endToken = endToken
    self.promptCache = promptCache
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.seed = seed
    self.greedy = greedy
  }
}

// MARK: - Model spec

/// One model entry in the matrix.
public struct BenchModelSpec: Sendable, Hashable, Codable {
  /// Identifier resolvable by `ModelCatalog` (slug, display name, or path).
  public let id: String
  /// Optional sliding-window context size. `nil` uses the model default.
  public let contextSize: Int?
  /// Per-model max token override. `nil` = use the variant's value.
  public let maxTokensOverride: Int?
  /// Per-model input byte override (useful for small-context models).
  public let maxInputBytesOverride: Int?

  public init(
    id: String,
    contextSize: Int? = nil,
    maxTokensOverride: Int? = nil,
    maxInputBytesOverride: Int? = nil
  ) {
    self.id = id
    self.contextSize = contextSize
    self.maxTokensOverride = maxTokensOverride
    self.maxInputBytesOverride = maxInputBytesOverride
  }
}

// MARK: - Bench config

/// Complete declarative definition of a benchmark run.
public struct BenchConfig: Sendable, Equatable {
  public static let defaultTimeout: TimeInterval = 900

  /// Directory containing prompt files. Globs from each variant resolve
  /// relative to here.
  public let promptsDir: String
  /// Directory where `<model>/<variant>-<prompt>.json` results go.
  public let resultsDir: String
  /// Optional repo root whose contents get dumped as the user message. When
  /// `nil`, the prompt file itself is treated as the full user message.
  public let repoPath: String?
  /// Which models to run.
  public let models: [BenchModelSpec]
  /// Which variants to run against each model.
  public let variants: [BenchVariant]
  /// Skip tests whose result JSON already exists. Makes restarts idempotent.
  public let skipExisting: Bool
  /// Hard timeout per individual test, in seconds.
  public let testTimeoutSeconds: TimeInterval
  /// Number of simultaneous test requests per model. Usually 1 because the
  /// upstream SwiftLM handles one completion at a time.
  public let parallelismPerModel: Int
  /// Free-form label stored with each result for later aggregation.
  public let runLabel: String
  public let warmupBatches: Int
  public let measuredBatches: Int?
  public let sustainedSeconds: Double?

  public var repeatedTrialsEnabled: Bool {
    warmupBatches > 0 || measuredBatches != nil || sustainedSeconds != nil
  }

  public init(
    promptsDir: String,
    resultsDir: String,
    repoPath: String? = nil,
    models: [BenchModelSpec],
    variants: [BenchVariant],
    skipExisting: Bool = true,
    testTimeoutSeconds: TimeInterval = BenchConfig.defaultTimeout,
    parallelismPerModel: Int = 1,
    runLabel: String = "",
    warmupBatches: Int = 0,
    measuredBatches: Int? = nil,
    sustainedSeconds: Double? = nil
  ) {
    self.promptsDir = promptsDir
    self.resultsDir = resultsDir
    self.repoPath = repoPath
    self.models = models
    self.variants = variants
    self.skipExisting = skipExisting
    self.testTimeoutSeconds = testTimeoutSeconds
    self.parallelismPerModel = parallelismPerModel
    self.runLabel = runLabel
    self.warmupBatches = warmupBatches
    self.measuredBatches = measuredBatches
    self.sustainedSeconds = sustainedSeconds
  }

  func validated() throws -> Self {
    guard parallelismPerModel > 0 else { throw BenchControlError("parallelism_per_model") }
    guard warmupBatches >= 0 else { throw BenchControlError("warmup_batches") }
    if let measuredBatches, measuredBatches < 1 {
      throw BenchControlError("measured_batches")
    }
    if let sustainedSeconds, !sustainedSeconds.isFinite || sustainedSeconds <= 0 {
      throw BenchControlError("sustained_seconds")
    }
    let temperatureRange = 0.0...2.0
    for variant in variants {
      if let temperature = variant.temperature, !temperatureRange.contains(temperature) {
        throw BenchControlError("temperature")
      }
      if let topP = variant.topP, !(0...1).contains(topP) || Float(topP) == 0 {
        throw BenchControlError("top_p")
      }
      if let topK = variant.topK, topK < -1 { throw BenchControlError("top_k") }
      if variant.greedy == .normalized, variant.temperature != 0 {
        throw BenchControlError("temperature (normalize_greedy requires zero)")
      }
    }
    return self
  }

  // MARK: - Matrix expansion

  /// All (model, variant, promptFile) triples the orchestrator will execute.
  public func expandMatrix(fileManager: FileManager = .default) -> [BenchCell] {
    var cells: [BenchCell] = []
    for model in models {
      for variant in variants {
        let prompts = resolvePrompts(variant: variant, fileManager: fileManager)
        for prompt in prompts {
          cells.append(
            BenchCell(
              model: model,
              variant: variant,
              promptFilename: prompt
            ))
        }
      }
    }
    return cells
  }

  private func resolvePrompts(variant: BenchVariant, fileManager: FileManager) -> [String] {
    guard let entries = try? fileManager.contentsOfDirectory(atPath: promptsDir) else { return [] }
    // Use a simple glob-to-regex mapping: `*` -> `.*`, `?` -> `.`.
    let pattern =
      "^"
      + variant.promptGlob
      .replacingOccurrences(of: ".", with: "\\.")
      .replacingOccurrences(of: "*", with: ".*")
      .replacingOccurrences(of: "?", with: ".") + "$"
    guard let re = try? NSRegularExpression(pattern: pattern) else { return [] }
    return entries.filter { name in
      let r = NSRange(name.startIndex..<name.endIndex, in: name)
      return re.firstMatch(in: name, range: r) != nil
    }.sorted()
  }
}

// MARK: - BenchControlError

struct BenchControlError: Error, CustomStringConvertible {
  let description: String

  init(_ field: String) {
    description = "Check the benchmark value for \(field)."
  }
}

// MARK: - BenchCell

/// A cell identifies one prompt, model and variant across all repetitions.
public struct BenchCell: Sendable, Equatable, Encodable {
  public let model: BenchModelSpec
  public let variant: BenchVariant
  /// Prompt filename, relative to `promptsDir`. Stem (minus `.txt`) becomes
  /// the result filename.
  public let promptFilename: String

  public init(model: BenchModelSpec, variant: BenchVariant, promptFilename: String) {
    self.model = model
    self.variant = variant
    self.promptFilename = promptFilename
  }

  /// Explicit end-token policies keep separate results for the same prompt.
  public func resultPath(under resultsDir: String) -> String {
    let cacheRoot = variant.promptCache == .cold ? "\(resultsDir)/cold" : resultsDir
    let root = variant.greedy == .normalized ? "\(cacheRoot)/normalized" : cacheRoot
    let modelSlug = BenchCell.sanitize(model.id)
    let stem = (promptFilename as NSString).deletingPathExtension
    if let endToken = variant.endToken {
      let name = BenchCell.sanitize(variant.name)
      let cap = model.maxTokensOverride ?? variant.maxTokens
      let directory = "\(name)-ignore_eos-\(endToken == .ignore)-\(cap)"
      return "\(root)/\(modelSlug)/\(directory)/\(stem).json"
    }
    return "\(root)/\(modelSlug)/\(stem).json"
  }

  /// Convert a model id (which may contain `/`) into a filesystem-safe slug.
  public static func sanitize(_ id: String) -> String {
    id.replacingOccurrences(of: "/", with: "_")
      .replacingOccurrences(of: " ", with: "_")
  }
}
