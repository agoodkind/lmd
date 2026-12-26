// swift-tools-version: 6.2
//
//  Package.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import PackageDescription

let root = URL(fileURLWithPath: #filePath)
  .deletingLastPathComponent()
  .appendingPathComponent("../../.make/dev/lmd")
  .resolvingSymlinksInPath()

let package = Package(
  name: "LMDModels",
  platforms: [.macOS(.v14)],
  products: [
    .library(name: "LMDModels", targets: ["LMDModels"])
  ],
  dependencies: [
    .package(path: root.appendingPathComponent("Packages/LMDGGUF").path),
    .package(path: root.appendingPathComponent("Packages/LMDWeights").path),
    .package(path: root.appendingPathComponent("Products/Patched/SwiftLM/mlx-swift-lm").path),
    .package(path: root.appendingPathComponent("Products/Patched/SwiftLM/mlx-swift").path),
  ],
  targets: [
    .target(
      name: "LMDModels",
      dependencies: [
        .product(name: "LMDGGUF", package: "LMDGGUF"),
        .product(name: "LMDWeights", package: "LMDWeights"),
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXDecisions", package: "mlx-swift-lm"),
        .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXScriptedLM", package: "mlx-swift-lm"),
      ],
      path: "Sources/LMDModels",
      swiftSettings: [.enableUpcomingFeature("StrictConcurrency")]
    )
  ]
)
