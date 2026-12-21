//
//  BenchConfigLoader.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//
import Foundation

private struct BenchConfigLoader: Decodable {
  let config: BenchConfig

  enum CodingKeys: String, CodingKey {
    case promptsDir, resultsDir, repoPath, runLabel, skipExisting, testTimeoutSeconds
    case parallelismPerModel, warmupBatches, measuredBatches, sustainedSeconds, models, variants
  }

  init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    config = try BenchConfig(
      promptsDir: fields.decode(String.self, forKey: .promptsDir),
      resultsDir: fields.decode(String.self, forKey: .resultsDir),
      repoPath: fields.decodeIfPresent(String.self, forKey: .repoPath),
      models: fields.decode([BenchModelSpec].self, forKey: .models),
      variants: fields.decode([BenchVariant].self, forKey: .variants),
      skipExisting: fields.decodeIfPresent(Bool.self, forKey: .skipExisting) ?? true,
      testTimeoutSeconds: fields.decodeIfPresent(Double.self, forKey: .testTimeoutSeconds)
        ?? BenchConfig.defaultTimeout,
      parallelismPerModel: fields.decodeIfPresent(Int.self, forKey: .parallelismPerModel) ?? 1,
      runLabel: fields.decodeIfPresent(String.self, forKey: .runLabel) ?? "",
      warmupBatches: fields.decodeIfPresent(Int.self, forKey: .warmupBatches) ?? 0,
      measuredBatches: fields.decodeIfPresent(Int.self, forKey: .measuredBatches),
      sustainedSeconds: fields.decodeIfPresent(Double.self, forKey: .sustainedSeconds)
    )
  }
}

// MARK: - Public loader

public enum BenchConfigLoadError: Error, Equatable {
  case fileNotFound(String)
  case invalidJSON(String)
  case emptyModels
  case emptyVariants
}

/// Load a `BenchConfig` from a JSON file.
public func loadBenchConfig(fromJSON path: String) throws -> BenchConfig {
  guard let data = FileManager.default.contents(atPath: path) else {
    throw BenchConfigLoadError.fileNotFound(path)
  }
  return try loadBenchConfig(fromJSON: data)
}

/// Load a `BenchConfig` from raw JSON bytes. Exposed for tests.
public func loadBenchConfig(fromJSON data: Data) throws -> BenchConfig {
  let config: BenchConfig
  do {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    config = try decoder.decode(BenchConfigLoader.self, from: data).config
  } catch {
    throw BenchConfigLoadError.invalidJSON("\(error)")
  }
  if config.models.isEmpty { throw BenchConfigLoadError.emptyModels }
  if config.variants.isEmpty { throw BenchConfigLoadError.emptyVariants }
  return try config.validated()
}
