// swift-tools-version: 6.2
//
//  Package.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import PackageDescription

let package = Package(
  name: "LMDModels",
  platforms: [.macOS(.v14)],
  products: [
    .library(name: "LMDModels", targets: ["LMDModels"])
  ],
  dependencies: [
    .package(path: "../../.make/dev/lmd/Products/Patched/SwiftLM/mlx-swift-lm"),
    .package(path: "../../.make/dev/lmd/Products/Patched/SwiftLM/mlx-swift"),
  ],
  targets: [
    .target(
      name: "LMDModels",
      dependencies: [
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
      ],
      path: "Sources/LMDModels",
      swiftSettings: [.enableUpcomingFeature("StrictConcurrency")]
    )
  ]
)
