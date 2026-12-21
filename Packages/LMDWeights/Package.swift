// swift-tools-version: 6.2
//
//  Package.swift
//  LMDWeights
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import PackageDescription

let packages = URL(fileURLWithPath: Context.packageDirectory).deletingLastPathComponent()
let root = packages.deletingLastPathComponent()

let package = Package(
  name: "LMDWeights",
  platforms: [.macOS(.v14)],
  products: [.library(name: "LMDWeights", targets: ["LMDWeights"])],
  dependencies: [
    .package(path: packages.appendingPathComponent("LMDGGUF").path),
    .package(path: root.appendingPathComponent("Products/Patched/SwiftLM/mlx-swift").path),
  ],
  targets: [
    .target(
      name: "LMDWeights",
      dependencies: [
        .product(name: "LMDGGUF", package: "LMDGGUF"),
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ],
      swiftSettings: [.enableUpcomingFeature("StrictConcurrency")]
    )
  ]
)
