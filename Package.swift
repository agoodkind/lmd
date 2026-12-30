// swift-tools-version: 6.2
//
//  Package.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-04-18.
//  Copyright © 2026, all rights reserved.
//

import PackageDescription

let strictConcurrency: [SwiftSetting] = [
  .enableUpcomingFeature("StrictConcurrency")
]

func nimbleTests(
  _ name: String,
  dependencies: [Target.Dependency],
  exclude: [String] = [],
  resources: [Resource]? = nil
) -> Target {
  .testTarget(
    name: name,
    dependencies: dependencies + [.product(name: "Nimble", package: "Nimble")],
    exclude: exclude,
    resources: resources,
    swiftSettings: strictConcurrency)
}

let package = Package(
  name: "lmd",
  platforms: [.macOS(.v26)],
  products: [
    .library(name: "AppLogger", targets: ["AppLogger"]),
    .library(name: "SwiftLMCore", targets: ["SwiftLMCore"]),
    .library(name: "SwiftLMMetrics", targets: ["SwiftLMMetrics"]),
    .library(name: "SwiftLMMetricsOTel", targets: ["SwiftLMMetricsOTel"]),
    .library(name: "SwiftLMTrace", targets: ["SwiftLMTrace"]),
    .library(name: "SwiftLMBackend", targets: ["SwiftLMBackend"]),
    .library(name: "SwiftLMEmbed", targets: ["SwiftLMEmbed"]),
    .library(name: "SwiftLMRuntime", targets: ["SwiftLMRuntime"]),
    .library(name: "SwiftLMMonitor", targets: ["SwiftLMMonitor"]),
    .library(name: "SwiftLMControl", targets: ["SwiftLMControl"]),
    .library(name: "LMDServeSupport", targets: ["LMDServeSupport"]),
    .library(name: "SwiftLMHostProtocol", targets: ["SwiftLMHostProtocol"]),
    .library(name: "BrokerConfigKeys", targets: ["BrokerConfigKeys"]),
  ],
  dependencies: [
    .package(url: "https://github.com/dduan/TOMLDecoder.git", exact: "0.4.5"),
    .package(url: "https://github.com/apple/swift-argument-parser", from: "1.7.0"),
    .package(url: "https://github.com/hummingbird-project/hummingbird", from: "2.22.0"),
    .package(url: "https://github.com/apple/swift-async-algorithms.git", from: "1.1.5"),
    .package(url: "https://github.com/apple/swift-nio-transport-services.git", from: "1.23.0"),
    .package(url: "https://github.com/apple/swift-log.git", from: "1.12.0"),
    .package(url: "https://github.com/apple/swift-metrics.git", from: "2.5.0"),
    .package(url: "https://github.com/apple/swift-distributed-tracing.git", from: "1.1.0"),
    .package(url: "https://github.com/swift-otel/swift-otel.git", from: "1.0.0"),
    .package(url: "https://github.com/swift-server/swift-service-lifecycle.git", from: "2.6.0"),
    .package(url: "https://github.com/Quick/Nimble.git", from: "14.0.0"),
    .package(path: "Products/Patched/mlx-swift-lm"),
    .package(path: "Products/Patched/mlx-swift"),
    .package(url: "https://github.com/huggingface/swift-huggingface.git", from: "1.0.2"),
    .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.3.2"),
  ],
  targets: [
    .target(
      name: "AppLogger",
      dependencies: [.product(name: "Logging", package: "swift-log")],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMHostProtocol",
      dependencies: [],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "BrokerConfigKeys",
      dependencies: ["AppLogger", .product(name: "TOMLDecoder", package: "TOMLDecoder")],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMCore",
      dependencies: ["AppLogger"],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMMetrics",
      dependencies: [
        .product(name: "Metrics", package: "swift-metrics"),
        .product(name: "Tracing", package: "swift-distributed-tracing"),
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMMetricsOTel",
      dependencies: [
        "SwiftLMMetrics",
        .product(name: "Metrics", package: "swift-metrics"),
        .product(name: "Instrumentation", package: "swift-distributed-tracing"),
        .product(name: "OTel", package: "swift-otel"),
        .product(name: "ServiceLifecycle", package: "swift-service-lifecycle"),
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMTrace",
      dependencies: [
        "AppLogger",
        "SwiftLMMetrics",
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMBackend",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
        .product(name: "Hub", package: "swift-transformers"),
        .product(name: "Tokenizers", package: "swift-transformers"),
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMEmbed",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMBackend",
        "SwiftLMHostProtocol",
        "SwiftLMTrace",
        "SwiftLMMetrics",
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
        .product(name: "Tokenizers", package: "swift-transformers"),
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMRuntime",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMTrace",
        "SwiftLMHostProtocol",
      ],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMMonitor",
      dependencies: ["AppLogger"],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "SwiftLMControl",
      dependencies: ["AppLogger", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMRuntime"],
      swiftSettings: strictConcurrency
    ),
    .target(
      name: "LMDServeSupport",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMBackend",
        "SwiftLMControl",
        "SwiftLMRuntime",
        "SwiftLMTrace",
        "SwiftLMMetrics",
        "SwiftLMHostProtocol",
        "BrokerConfigKeys",
        .product(name: "Hummingbird", package: "hummingbird"),
        .product(name: "AsyncAlgorithms", package: "swift-async-algorithms"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
      ],
      swiftSettings: strictConcurrency
    ),

    .executableTarget(
      name: "lmd",
      dependencies: [
        .product(name: "ArgumentParser", package: "swift-argument-parser"),
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMRuntime",
        "SwiftLMControl",
      ]
    ),
    .executableTarget(
      name: "lmd-model-host",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMBackend",
        "SwiftLMEmbed",
        "SwiftLMMetrics",
        "SwiftLMMetricsOTel",
        "SwiftLMTrace",
        "SwiftLMHostProtocol",
        "LMDServeSupport",
        .product(name: "MLX", package: "mlx-swift"),
      ],
      path: "Sources/lmd-model-host"
    ),
    .executableTarget(
      name: "lmd-serve",
      dependencies: [
        "AppLogger",
        "SwiftLMCore",
        "SwiftLMEmbed",
        "SwiftLMRuntime",
        "SwiftLMMonitor",
        "SwiftLMControl",
        "SwiftLMMetrics",
        "SwiftLMMetricsOTel",
        "SwiftLMTrace",
        "SwiftLMHostProtocol",
        "LMDServeSupport",
        .product(name: "Hummingbird", package: "hummingbird"),
        .product(name: "ServiceLifecycle", package: "swift-service-lifecycle"),
        .product(name: "AsyncAlgorithms", package: "swift-async-algorithms"),
        .product(name: "NIOTransportServices", package: "swift-nio-transport-services"),
        .product(name: "HuggingFace", package: "swift-huggingface"),
      ],
      path: "Sources/lmd-serve"
    ),
    .testTarget(
      name: "MLXTests",
      dependencies: [.product(name: "MLX", package: "mlx-swift")],
      path: "Products/Patched/mlx-swift/Tests/MLXTests/LMD"
    ),
    .testTarget(
      name: "AppLoggerTests",
      dependencies: ["AppLogger"],
      swiftSettings: strictConcurrency
    ),
    nimbleTests("SwiftLMCoreTests", dependencies: ["SwiftLMCore"]),
    nimbleTests(
      "SwiftLMBackendTests",
      dependencies: [
        "AppLogger", "SwiftLMBackend",
        "SwiftLMCore",
        .product(name: "Hummingbird", package: "hummingbird"),
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
        .product(name: "Tokenizers", package: "swift-transformers"),
      ],
      resources: [.copy("Fixtures/GemmaVideoTokenizer")]),
    nimbleTests(
      "SwiftLMEmbedTests",
      dependencies: [
        "SwiftLMEmbed", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMTrace",
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
        .product(name: "Tokenizers", package: "swift-transformers"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "MLX", package: "mlx-swift"),
      ]),
    nimbleTests("SwiftLMMonitorTests", dependencies: ["SwiftLMMonitor"]),
    nimbleTests(
      "SwiftLMMetricsTests",
      dependencies: [
        "SwiftLMMetrics",
        .product(name: "Metrics", package: "swift-metrics"),
      ]),
    nimbleTests(
      "SwiftLMRuntimeTests",
      dependencies: [
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        "SwiftLMRuntime", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMTrace",
      ]),
    nimbleTests(
      "SwiftLMControlTests", dependencies: ["SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime"]),
    nimbleTests(
      "LMDServeTests",
      dependencies: [
        "lmd-serve", "LMDServeSupport", "SwiftLMMetrics", "SwiftLMCore", "SwiftLMRuntime",
        "SwiftLMHostProtocol",
        "BrokerConfigKeys",
        .product(name: "Hummingbird", package: "hummingbird"),
        .product(name: "HummingbirdTesting", package: "hummingbird"),
      ]),
    nimbleTests("SwiftLMHostProtocolTests", dependencies: ["SwiftLMHostProtocol"]),
    nimbleTests(
      "LMDModelHostTests",
      dependencies: [
        "lmd-model-host", "LMDServeSupport", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMRuntime",
        .product(name: "MLX", package: "mlx-swift"),
      ]),
    nimbleTests(
      "IntegrationTests",
      dependencies: [
        "SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime", "SwiftLMHostProtocol",
      ]),
  ]
)
