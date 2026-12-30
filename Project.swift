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
  "MLX", "MLXNN", "MLXLMCommon", "MLXVLM", "MLXHuggingFace", "Tokenizers",
]

let tests: [Target] = [
  testTarget("AppLoggerTests", ["AppLogger"]),
  testTarget("SwiftLMCoreTests", ["SwiftLMCore"]),
  testTarget(
    "SwiftLMBackendTests",
    ["SwiftLMBackend", "SwiftLMCore"]
      + ["AppLogger"],
    external: modelTestLibraries + ["Hummingbird"],
    resources: [.folderReference(path: "Tests/SwiftLMBackendTests/Fixtures/GemmaVideoTokenizer")]),
  testTarget(
    "SwiftLMEmbedTests",
    ["SwiftLMEmbed", "SwiftLMCore", "SwiftLMTrace"],
    external: modelTestLibraries),
  testTarget("SwiftLMMonitorTests", ["SwiftLMMonitor"]),
  testTarget("SwiftLMMetricsTests", ["SwiftLMMetrics"], external: ["Metrics"]),
  testTarget(
    "SwiftLMRuntimeTests",
    ["SwiftLMRuntime", "SwiftLMCore", "SwiftLMHostProtocol", "SwiftLMTrace"],
    external: ["MLXLMCommon", "MLXVLM"]),
  testTarget("SwiftLMControlTests", ["SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime"]),
  testTarget(
    "LMDServeTests",
    [
      "lmd-serve", "LMDServeSupport", "SwiftLMCore", "SwiftLMRuntime", "SwiftLMHostProtocol",
      "SwiftLMMetrics", "BrokerConfigKeys",
    ],
    external: ["Hummingbird", "HummingbirdTesting"]),
  testTarget("LMDModelHostTests", ["lmd-model-host", "SwiftLMHostProtocol", "SwiftLMCore"]),
  testTarget("IntegrationTests", ["SwiftLMControl", "SwiftLMCore", "SwiftLMRuntime"]),
]

let testTargetNames = tests.map(\.name)

let commandLineToolSchemes = ["lmd", "lmd-serve", "lmd-model-host"].map { name in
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
        .external(name: "MLX"),
        .external(name: "MLXNN"),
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
        .external(name: "MLX"),
        .external(name: "MLXNN"),
        .external(name: "MLXLMCommon"),
        .external(name: "MLXHuggingFace"),
        .external(name: "Tokenizers"),
      ]
    ),
    frameworkTarget(
      "SwiftLMRuntime",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMHostProtocol"),
      ]
    ),
    frameworkTarget(
      "SwiftLMMonitor",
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
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMRuntime"),
        .target(name: "SwiftLMControl"),
      ],
      settings: swiftSixSettings
    ),
    commandLineTarget(
      "lmd-model-host",
      bundleIdSuffix: "model-host",
      dependencies: [
        .target(name: "AppLogger"),
        .target(name: "SwiftLMCore"),
        .target(name: "SwiftLMBackend"),
        .target(name: "SwiftLMEmbed"),
        .target(name: "SwiftLMMetrics"),
        .target(name: "SwiftLMTrace"),
        .target(name: "SwiftLMHostProtocol"),
        .target(name: "LMDServeSupport"),
        .external(name: "MLX"),
      ]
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
        .external(name: "NIOTransportServices"),
        .external(name: "HuggingFace"),
      ],
      settings: lmdServeSettings
    ),
  ] + tests,
  schemes: commandLineToolSchemes + [testScheme]
)
