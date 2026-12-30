// swift-tools-version: 6.1
//
//  Package.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-10.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import PackageDescription

#if TUIST
  import struct ProjectDescription.PackageSettings

  let packageSettings = PackageSettings(baseProductType: .staticFramework)
#endif

let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
let prepared = root.appendingPathComponent("Products/Patched")

let package = Package(
  name: "LMDDependencies",
  platforms: [.macOS(.v14)],
  dependencies: [
    .package(url: "https://github.com/dduan/TOMLDecoder.git", exact: "0.4.5"),
    .package(url: "https://github.com/swift-server/swift-service-lifecycle.git", from: "2.6.0"),
    .package(url: "https://github.com/apple/swift-argument-parser", from: "1.7.0"),
    .package(url: "https://github.com/hummingbird-project/hummingbird", from: "2.22.0"),
    .package(url: "https://github.com/apple/swift-async-algorithms.git", from: "1.1.5"),
    .package(url: "https://github.com/apple/swift-nio-transport-services.git", from: "1.23.0"),
    .package(url: "https://github.com/apple/swift-log.git", from: "1.12.0"),
    .package(url: "https://github.com/apple/swift-metrics.git", from: "2.5.0"),
    .package(url: "https://github.com/apple/swift-distributed-tracing.git", from: "1.1.0"),
    .package(path: prepared.appendingPathComponent("mlx-swift-lm").path),
    .package(path: prepared.appendingPathComponent("mlx-swift").path),
    .package(url: "https://github.com/huggingface/swift-huggingface.git", from: "1.0.2"),
    .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.3.2"),
  ]
)
