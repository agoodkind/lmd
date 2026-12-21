//
//  BenchConfigLoaderTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import SwiftLMRuntime

final class BenchConfigLoaderTests: XCTestCase {
  func testLoadsMinimalConfig() throws {
    let json = """
      {
        "prompts_dir": "/tmp/p",
        "results_dir": "/tmp/r",
        "models": [{"id": "mlx-community/Qwen3-Coder-30B-A3B"}],
        "variants": [{"name": "review", "prompt_glob": "review-*.txt"}]
      }
      """
    let cfg = try loadBenchConfig(fromJSON: Data(json.utf8))
    expect(cfg.promptsDir) == "/tmp/p"
    expect(cfg.resultsDir) == "/tmp/r"
    expect(cfg.models.count) == 1
    expect(cfg.variants.count) == 1
    expect(cfg.variants.first?.maxInputBytes) == 300_000  // default
    expect(cfg.skipExisting) == true  // default
  }

  func testRespectsAllOverrides() throws {
    let json = """
      {
        "prompts_dir": "/p",
        "results_dir": "/r",
        "repo_path": "/code",
        "run_label": "tonight",
        "skip_existing": false,
        "test_timeout_seconds": 120,
        "parallelism_per_model": 4,
        "models": [
          {
            "id": "x",
            "context_size": 131072,
            "max_tokens_override": 4096,
            "max_input_bytes_override": 100000
          }
        ],
        "variants": [
          {
            "name": "think",
            "prompt_glob": "*.txt",
            "max_input_bytes": 50000,
            "max_tokens": 16384,
            "thinking": true
          }
        ]
      }
      """
    let cfg = try loadBenchConfig(fromJSON: Data(json.utf8))
    expect(cfg.runLabel) == "tonight"
    expect(cfg.skipExisting) == false
    expect(cfg.testTimeoutSeconds) == 120
    expect(cfg.parallelismPerModel) == 4
    expect(cfg.models[0].contextSize) == 131_072
    expect(cfg.models[0].maxTokensOverride) == 4_096
    expect(cfg.models[0].maxInputBytesOverride) == 100_000
    expect(cfg.variants[0].maxInputBytes) == 50_000
    expect(cfg.variants[0].maxTokens) == 16_384
    expect(cfg.variants[0].thinking) == true
  }

  func testTrialControlsMatchAcrossJSONAndTOML() throws {
    let json = """
      {"prompts_dir":"p", "results_dir":"r", "warmup_batches":1, "measured_batches":5,
       "sustained_seconds":2.5, "models":[{"id":"fixture/dense"}],
       "variants":[{"name":"short","prompt_glob":"*.txt","temperature":0,
       "top_p":0.8,"top_k":12,"seed":-8,"ignore_eos":true}]}
      """
    let toml = """
      prompts_dir = "p"
      results_dir = "r"
      warmup_batches = 1
      measured_batches = 5
      sustained_seconds = 2.5
      [[models]]
      id = "fixture/dense"
      [[variants]]
      name = "short"
      prompt_glob = "*.txt"
      temperature = 0
      top_p = 0.8
      top_k = 12
      seed = -8
      ignore_eos = true
      """
    let config = try loadBenchConfig(fromJSON: Data(json.utf8))
    expect(try loadBenchConfig(fromTOMLText: toml)) == config
    expect(config.repeatedTrialsEnabled) == true
    expect(config.measuredBatches) == 5
    expect(config.warmupBatches) == 1
    expect(config.sustainedSeconds) == 2.5
    expect(config.variants.first?.temperature) == 0
    expect(config.variants.first?.topP) == 0.8
    expect(config.variants.first?.topK) == 12
    expect(config.variants.first?.seed) == -8
    expect(config.variants.first?.endToken) == .ignore
    for (good, invalid) in [
      ("warmup_batches = 1", "-1"), ("measured_batches = 5", "0"),
      ("sustained_seconds = 2.5", "-1"), ("temperature = 0", "3"),
      ("top_p = 0.8", "0"), ("top_k = 12", "-2"), ("seed = -8", "2.5"),
    ] {
      let parts = good.components(separatedBy: " = ")
      let badTOML = toml.replacingOccurrences(of: good, with: "\(parts[0]) = \(invalid)")
      let badJSON = json.replacingOccurrences(
        of: "\"\(parts[0])\":\(parts[1])", with: "\"\(parts[0])\":\(invalid)")
      expect(try loadBenchConfig(fromTOMLText: badTOML)).to(throwError())
      expect(try loadBenchConfig(fromJSON: Data(badJSON.utf8))).to(throwError())
    }
  }

  func testRejectsEmptyModels() {
    let json = """
      {"prompts_dir": "/p", "results_dir": "/r", "models": [], "variants": [{"name": "v", "prompt_glob": "*"}]}
      """
    expect { try loadBenchConfig(fromJSON: Data(json.utf8)) }
      .to(throwError(BenchConfigLoadError.emptyModels))
  }

  func testRejectsEmptyVariants() {
    let json = """
      {"prompts_dir": "/p", "results_dir": "/r", "models": [{"id": "m"}], "variants": []}
      """
    expect { try loadBenchConfig(fromJSON: Data(json.utf8)) }
      .to(throwError(BenchConfigLoadError.emptyVariants))
  }

  func testMissingRequiredFieldIsInvalidJSON() {
    let json = """
      {"prompts_dir": "/p", "models": [{"id": "m"}], "variants": [{"name": "v", "prompt_glob": "*"}]}
      """
    do {
      _ = try loadBenchConfig(fromJSON: Data(json.utf8))
      fail("expected invalidJSON")
    } catch let error as BenchConfigLoadError {
      if case .invalidJSON = error {
        return
      }
      fail("expected invalidJSON, got \(error)")
    } catch {
      fail("expected invalidJSON, got \(error)")
    }
  }
}
