//
//  InferenceFixtures+Catalog.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceFixtureCatalog")

extension InferenceFixtures {
  private static let models = [
    "media": [
      "fixture/d1-omni": "omni/model",
      "lmd-fixtures/d1-lfm3-omni": "omni-lfm3/models/lmd-fixtures/d1-lfm3-omni",
      "fixture/deepseek-ocr2": "ocr2/model",
      "fixture/unlimited-ocr-base": "unlimited-crops/unlimited-ocr-base-fixture",
      "fixture/glm45v-moe": "glm45",
      "fixture/qwen3-vl-batch": "batch-vision",
    ],
    "architectures": [
      "kimi-review/k3": "kimi/models/kimi-review/k3",
      "kimi-review/k31": "kimi/models/kimi-review/k31",
      "fixture/deepseek-v41-vision": "v41/fixture/deepseek-v41-vision",
      "fixture/inkling-reduced": "inkling/inkling-reduced",
      "fixture/inkling-nvfp4-reduced": "inkling-packed/inkling-nvfp4-reduced",
      "fixture/qwen3-omni": "qwen3-omni/fixture/qwen3-omni",
    ],
    "speech": [
      "fixture/kokoro": "kokoro/kokoro",
      "fixture/kitten-tts": "kitten/models/fixture/kitten-tts",
      "lmd-fixtures/whisper-upload": "whisper/models/lmd-fixtures/whisper-upload",
      "fixture/granite-ctc": "granite/models/fixture/granite-ctc",
    ],
    "embeddings": [
      "fixture/colqwen25": "colqwen25/colqwen25-fixture",
      "fixture/embedding-gemma2": "gemma2/embedding-gemma2-fixture",
      "fixture/qwen3-vl-embedding": "qwen3-vl/Qwen3-VL-Embedding-Fixture",
      "fixture/lfm2-embedding": "lfm2/lfm2-embedding-fixture",
      "fixture/siglip2-naflex": "siglip2/siglip2-naflex-fixture",
      "fixture/siglip-fixed": "siglip-fixed/models/fixture/siglip-fixed",
      "fixture/qwen2-code-embedding": "qwen2-code/qwen2-code-embedding",
    ],
    "draft": [
      "fixture/inkling-target": "inkling-draft/inkling-target",
      "fixture/inkling-dflash2": "inkling-draft/inkling-dflash2",
      "fixture/qwen36-moe-target": "qwen36/qwen36-moe-target",
      "fixture/qwen36-moe-dflash2": "qwen36/qwen36-moe-dflash2",
      "fixture/Qwen3.8-27B-reduced": "qwen38/fixture/Qwen3.8-27B-reduced",
      "fixture/qwen38-explicit-draft": "qwen38/fixture/qwen38-explicit-draft",
      "fixture/flint-target": "flint/flint-target",
      "fixture/flint-dflash2": "flint/flint-dflash2",
      "fixture/flash-next-target": "flash-next/flash-next-target",
      "fixture/flash-next-dflash2": "flash-next/flash-next-dflash2",
      "fixture/ornith-target": "ornith/ornith-target",
      "fixture/ornith-positive-draft": "ornith/ornith-positive-draft",
      "fixture/ornith-negative-draft": "ornith/ornith-negative-draft",
      "fixture/paired-target": "dense",
      "fixture/paired-draft": "dense",
      "fixture/packed-target": "dense",
      "fixture/native-draft": "dense",
    ],
    "experts": ["fixture/qwen35-streaming": "qwen35-experts/fixture/qwen35-streaming"],
    "mtp": [
      "fixture/native-mtp-target": "native-mtp/models/fixture/native-mtp-target",
      "fixture/mtp-turbo": "native-mtp/models/fixture/native-mtp-target",
      "fixture/mtp-turbo-experts": "mtp-experts",
      "fixture/gguf-mtp/qwen35-moe-mtp.gguf": "gguf-mtp/qwen35-moe-mtp.gguf",
    ],
    "lifecycle": [
      "fixture/minimax-m3-vl": "minimax/fixture/minimax-m3-vl",
      "fixture/dense": "dense",
      "fixture/utf17": "utf17",
      "fixture/qwen2-code-embedding": "qwen2-code/qwen2-code-embedding",
      "fixture/qwen2-coreml-prefill": "coreml/qwen2-coreml-prefill",
      "lmd-fixtures/Qwen35-Video-Smoke": "video/Qwen35-Video-Smoke",
    ],
  ]

  static func install(fixtures: URL, catalog: URL, suites: Set<String>) throws {
    var selected: [String: String] = [:]
    for suite in suites {
      if let entries = models[suite] {
        selected.merge(entries) { first, _ in first }
      }
    }
    if !suites.isDisjoint(with: ["mtp", "experts"]) {
      selected["fixture/mtp-experts"] = "mtp-experts"
    }
    if !suites.isDisjoint(with: ["draft", "experts"]) {
      selected["fixture/qwen4-dflash2-target"] = "qwen4/fixture/qwen4-dflash2-target"
      selected["incoai/Qwen4-35B-A3B-DFlash2"] = "qwen4/incoai/Qwen4-35B-A3B-DFlash2"
    }
    if suites.contains("architectures") {
      for name in ["config.json", "model.safetensors"] {
        selected["fixture/qwen3-omni-incomplete/\(name)"] = "qwen3-omni/fixture/qwen3-omni/\(name)"
      }
    }
    for (identifier, path) in selected {
      let destination = catalog.appending(path: identifier)
      try FileManager.default.createDirectory(
        at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
      try FileManager.default.copyItem(at: fixtures.appending(path: path), to: destination)
    }
    try configureDrafts(catalog, suites: suites)
    log.info("fixtures.installed count=\(selected.count, privacy: .public)")
  }
}
