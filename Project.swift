//
//  Project.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-10.
//  Copyright © 2026, all rights reserved.
//

import ProjectDescription

/// The editor indent and tab width applied to the generated project's text settings.
private let editorTextWidth: UInt = 2

let swiftSixSettings: Settings = .settings(
  base: [
    "SWIFT_VERSION": "6.0",
    "OTHER_SWIFT_FLAGS": [
      "$(inherited)",
      "-enable-upcoming-feature",
      "StrictConcurrency",
    ],
  ]
)

let swiftFiveSettings: Settings = .settings(
  base: [
    "SWIFT_VERSION": "5.0"
  ]
)

let lmdServeSettings: Settings = .settings(
  base: [
    "SWIFT_VERSION": "6.0",
    "PRODUCT_MODULE_NAME": "lmd_serve",
  ]
)

let deploymentTargets: DeploymentTargets = .macOS("14.0")

func frameworkTarget(
  _ name: String,
  dependencies: [TargetDependency] = [],
  sources: SourceFilesList? = nil,
  platforms: DeploymentTargets = deploymentTargets,
  settings: Settings = swiftSixSettings
) -> Target {
  .target(
    name: name,
    destinations: .macOS,
    product: .staticFramework,
    bundleId: "io.goodkind.lmd.\(name)",
    deploymentTargets: platforms,
    sources: sources ?? ["Sources/\(name)/**/*.swift"],
    dependencies: dependencies,
    settings: settings
  )
}

func commandLineTarget(
  _ name: String,
  bundleIdSuffix: String,
  dependencies: [TargetDependency],
  settings: Settings? = nil
) -> Target {
  .target(
    name: name,
    destinations: .macOS,
    product: .commandLineTool,
    bundleId: "io.goodkind.lmd.\(bundleIdSuffix)",
    deploymentTargets: deploymentTargets,
    sources: ["Sources/\(name)/**/*.swift"],
    dependencies: dependencies,
    settings: settings
  )
}

func testTarget(
  _ name: String,
  _ modules: [String],
  external: [String] = [],
  resources: ResourceFileElements? = nil
) -> Target {
  .target(
    name: name,
    destinations: .macOS,
    product: .unitTests,
    bundleId: "io.goodkind.lmd.\(name)",
    deploymentTargets: deploymentTargets,
    sources: ["Tests/\(name)/**/*.swift"],
    resources: resources,
    dependencies: modules.map { .target(name: $0) } + external.map { .external(name: $0) },
    settings: swiftSixSettings
  )
}

let modelTestLibraries = [
  "LMDModels", "MLXLLM", "MLX", "MLXNN", "MLXLMCommon", "MLXVLM", "MLXHuggingFace", "Tokenizers",
]

let tests: [Target] = [
  testTarget("AppLoggerTests", ["AppLogger"]),
  testTarget("SwiftLMCoreTests", ["SwiftLMCore"]),
  testTarget(
    "SwiftLMBackendTests",
    ["DFlash", "LMDServing", "MLXInferenceCore", "SwiftLM", "SwiftLMBackend", "SwiftLMCore"]
      + ["AppLogger"],
    external: modelTestLibraries + ["Hummingbird"],
    resources: [.folderReference(path: "Tests/SwiftLMBackendTests/Fixtures/GemmaVideoTokenizer")]),
  testTarget(
    "SwiftLMEmbedTests",
    ["SwiftLMEmbed", "SwiftLMCore", "SwiftLMTrace"],
    external: modelTestLibraries + ["MLXEmbedders"]),
  testTarget("SwiftLMMonitorTests", ["SwiftLMMonitor"]),
  testTarget("LMDBenchToolTests", ["LMDBenchTool"]),
  testTarget("SwiftLMMetricsTests", ["SwiftLMMetrics"], external: ["Metrics"]),
  testTarget(
    "SwiftLMRuntimeTests",
    ["SwiftLMRuntime", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMTrace"],
    external: ["LMDGGUF", "LMDModels", "MLXLLM", "MLXLMCommon", "MLXVLM"]),
  testTarget("SwiftLMControlTests", ["SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime"]),
  testTarget("SwiftLMTUITests", ["SwiftLMTUI"]),
  testTarget(
    "LMDServeTests",
    ["lmd-serve", "LMDServeSupport", "SwiftLMCore", "BrokerConfigKeys"],
    external: ["Hummingbird"],
    resources: ["Tests/LMDServeTests/Fixtures/mcp_conversation_peer.rb"]),
  testTarget("LMDTests", ["lmd"]),
  testTarget("IntegrationTests", ["SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime"]),
]

let testTargetNames = tests.map(\.name)

let commandLineToolSchemes = ["lmd", "lmd-serve", "SwiftLM"].map { name in
  Scheme.scheme(
    name: name,
    buildAction: .buildAction(targets: [.target(name)]),
    runAction: .runAction(
      executable: .executable(.target(name)),
      customWorkingDirectory: .relativeToRoot(".")
    )
  )
}

let testScheme = Scheme.scheme(
  name: "LMDTests",
  buildAction: .buildAction(targets: testTargetNames.map { .target($0) }),
  testAction: .targets(testTargetNames.map { .testableTarget(target: .target($0)) })
)

let project = Project(
  name: "LMD",
  organizationName: "Goodkind",
  options: .options(
    automaticSchemesOptions: .disabled,
    textSettings: .textSettings(indentWidth: editorTextWidth, tabWidth: editorTextWidth)
  ),
  targets: [
    frameworkTarget(
      "AppLogger",
      dependencies: [.external(name: "Logging")]
    ),
    frameworkTarget(
      "DFlash",
      dependencies: [
        .target(name: "AppLogger"),
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "LMDModels"),
      ],
      sources: [
        "Packages/Inference/*/DFlash/**/*.swift",
        .glob(
          "Products/Patched/SwiftLM/Sources/DFlash/*.swift",
          excluding: ["Products/Patched/SwiftLM/Sources/DFlash/DFlashKernelsOptimized.swift"]),
      ],
      settings: .settings(base: [
        "SWIFT_VERSION": "5.0",
        "OTHER_SWIFT_FLAGS": "$(inherited) -package-name lmd",
      ])
    ),
    frameworkTarget(
      "MLXInferenceCore",
      dependencies: [
        .target(name: "AppLogger"),
        .external(name: "LMDModels"),
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXLLM"),
        .external(name: "MLXVLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXHuggingFace"),
        .external(name: "Hub"),
        .external(name: "Tokenizers"),
      ],
      sources: [
        "Packages/Inference/*/MLXInferenceCore/**/*.swift",
        "Products/Patched/SwiftLM/Sources/MLXInferenceCore/ALM/*.swift",
        .glob(
          "Products/Patched/SwiftLM/Sources/MLXInferenceCore/*.swift",
          excluding: ["Products/Patched/SwiftLM/Sources/MLXInferenceCore/InferenceEngine.swift"]),
      ],
      settings: .settings(base: [
        "SWIFT_VERSION": "5.0",
        "SWIFT_STRICT_CONCURRENCY": "complete",
        "OTHER_SWIFT_FLAGS": "$(inherited) -package-name lmd",
      ])
    ),
    .target(
      name: "SwiftLM",
      destinations: .macOS,
      product: .commandLineTool,
      bundleId: "io.goodkind.lmd.SwiftLM",
      deploymentTargets: .macOS("26.0"),
      sources: [
        "Packages/Inference/*/SwiftLM/**/*.swift",
        "Products/Patched/SwiftLM/Sources/SwiftLM/*.swift",
      ],
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "DFlash"),
        .target(name: "LMDServing"),
        .target(name: "MLXInferenceCore"),
        .external(name: "LMDModels"),
        .external(name: "ArgumentParser"),
        .external(name: "Hummingbird"),
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXDecisions"),
        .external(name: "MLXGuidedGeneration"),
        .external(name: "MLXHuggingFace"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXRerankers"),
        .external(name: "MLXVLM"),
        .external(name: "Hub"),
        .external(name: "Tokenizers"),
      ],
      settings: .settings(base: [
        "SWIFT_VERSION": "5.0",
        "OTHER_SWIFT_FLAGS": "$(inherited) -package-name lmd",
      ])
    ),
    frameworkTarget(
      "LMDServing",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "DFlash"),
        .external(name: "LMDModels"),
        .external(name: "ArgumentParser"),
        .external(name: "Hummingbird"),
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXDecisions"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXVLM"),
      ],
      sources: ["Packages/Inference/*/LMDServing/**/*.swift"],
      platforms: .macOS("26.0"),
      settings: .settings(base: [
        "SWIFT_VERSION": "6.0",
        "OTHER_SWIFT_FLAGS": "$(inherited) -package-name lmd",
      ])
    ),
    frameworkTarget(
      "SwiftLMCore",
      dependencies: [.target(name: "AppLogger")]
    ),
    frameworkTarget(
      "SwiftLMMetrics",
      dependencies: [
        .external(name: "Metrics"),
        .external(name: "Tracing"),
      ]
    ),
    frameworkTarget(
      "SwiftLMHostProtocol",
      dependencies: []
    ),
    frameworkTarget(
      "BrokerConfigKeys",
      dependencies: [.target(name: "AppLogger"), .external(name: "TOMLDecoder")]
    ),
    frameworkTarget(
      "SwiftLMTrace",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMMetrics"),
        .external(name: "MLXLMCommon"),
      ]
    ),
    frameworkTarget(
      "SwiftLMBackend",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .external(name: "LMDModels"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXVLM"),
        .external(name: "MLXHuggingFace"),
        .external(name: "Hub"),
        .external(name: "Tokenizers"),
      ]
    ),
    frameworkTarget(
      "SwiftLMEmbed",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMBackend"),
        .target(name: "SwiftLMHostProtocol"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMMetrics"),
        .external(name: "LMDModels"),
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXEmbedders"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXVLM"),
        .external(name: "MLXHuggingFace"),
        .external(name: "Tokenizers"),
      ]
    ),
    frameworkTarget(
      "SwiftLMRuntime",
      dependencies: [
        .external(name: "LMDGGUF"),
        .target(name: "AppLogger"),
        .target(name: "BrokerConfigKeys"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMHostProtocol"),
        .external(name: "LMDModels"),
        .external(name: "MLXLLM"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXVLM"),
        .external(name: "SMCFanXPCClient"),
      ]
    ),
    frameworkTarget(
      "SwiftLMMonitor",
      dependencies: [
        .target(name: "AppLogger")
      ]
    ),
    frameworkTarget(
      "SwiftLMTUI",
      dependencies: [
        .target(name: "AppLogger")
      ]
    ),
    frameworkTarget(
      "SwiftLMControl",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMHostProtocol"),
        .target(name: "SwiftLMRuntime"),
      ]
    ),
    .target(
      name: "LMDTUIHost",
      destinations: .macOS,
      product: .staticFramework,
      bundleId: "io.goodkind.lmd.LMDTUIHost",
      deploymentTargets: deploymentTargets,
      sources: ["Sources/lmd-tui/**/*.swift"],
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMTUI"),
        .target(name: "SwiftLMControl"),
      ],
      settings: swiftFiveSettings
    ),
    .target(
      name: "LMDBenchTool",
      destinations: .macOS,
      product: .staticFramework,
      bundleId: "io.goodkind.lmd.LMDBenchTool",
      deploymentTargets: deploymentTargets,
      sources: ["Sources/lmd-bench/**/*.swift"],
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "BrokerConfigKeys"),
        .target(name: "SwiftLMBackend"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMMonitor"),
      ],
      settings: swiftFiveSettings
    ),
    .target(
      name: "LMDQATool",
      destinations: .macOS,
      product: .staticFramework,
      bundleId: "io.goodkind.lmd.LMDQATool",
      deploymentTargets: deploymentTargets,
      sources: ["Sources/lmd-qa/**/*.swift"],
      dependencies: [
        .external(name: "SwiftTerm")
      ],
      settings: swiftFiveSettings
    ),
    frameworkTarget(
      "LMDServeSupport",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMBackend"),
        .target(name: "SwiftLMControl"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMMetrics"),
        .target(name: "SwiftLMHostProtocol"),
        .target(name: "BrokerConfigKeys"),
        .external(name: "Hummingbird"),
        .external(name: "AsyncAlgorithms"),
        .external(name: "MLXLMCommon"),
      ]
    ),
    commandLineTarget(
      "lmd",
      bundleIdSuffix: "cli",
      dependencies: [
        .external(name: "ArgumentParser"),
        .target(name: "AppLogger"),
        .target(name: "LMDServeSupport"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMBackend"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMControl"),
        .target(name: "SwiftLMMonitor"),
        .external(name: "MLX"),
        .external(name: "MLXLMCommon"),
        .target(name: "LMDTUIHost"),
        .target(name: "LMDBenchTool"),
        .target(name: "LMDQATool"),
      ],
      settings: swiftSixSettings
    ),
    commandLineTarget(
      "lmd-serve",
      bundleIdSuffix: "serve",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMEmbed"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMMonitor"),
        .target(name: "SwiftLMControl"),
        .target(name: "SwiftLMMetrics"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMHostProtocol"),
        .target(name: "LMDServeSupport"),
        .external(name: "Hummingbird"),
        .external(name: "ServiceLifecycle"),
        .external(name: "AsyncAlgorithms"),
        .external(name: "MLXLLM"),
        .external(name: "MCP"),
        .external(name: "NIOTransportServices"),
        .external(name: "HuggingFace"),
      ],
      settings: lmdServeSettings
    ),
  ] + tests,
  schemes: commandLineToolSchemes + [testScheme]
)
