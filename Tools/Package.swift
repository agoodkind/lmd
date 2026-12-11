// swift-tools-version: 6.2
//
//  Package.swift
//  lmd-dev
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-06-14.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import PackageDescription

// Resolve the repo root from this manifest's own location so a worktree checkout works,
// and derive the package identity from its basename since SwiftPM keys a path
// dependency by directory name (`lmd` in the primary checkout, the worktree name
// in a linked worktree).
let repoRootURL = URL(fileURLWithPath: #filePath)
  .deletingLastPathComponent()
  .deletingLastPathComponent()
let repoRootPackageName = repoRootURL.lastPathComponent

// Resolve swift-makefile from SWIFT_MK_DEV_DIR when developing the engine locally,
// or from the .make snapshot that bootstrap.mk and swift.mk provision from
// agoodkind/swift-makefile@main so lmd-dev and lmd-maintenance always build against
// the latest engine without a stale Tools/Package.resolved pin.
let swiftMakefilePath: String = {
  let devDir =
    ProcessInfo.processInfo.environment["SWIFT_MK_DEV_DIR"]?
    .trimmingCharacters(in: .whitespaces) ?? ""
  if !devDir.isEmpty {
    return devDir
  }
  return repoRootURL.appendingPathComponent(".make").standardizedFileURL.path
}()
let swiftMakefileDependency = Package.Dependency.package(path: swiftMakefilePath)
let swiftMakefilePackageName = URL(fileURLWithPath: swiftMakefilePath).lastPathComponent

var products: [Product] = [
  .executable(name: "lmd-maintenance", targets: ["lmd-maintenance"])
]
var dependencies: [Package.Dependency] = [
  swiftMakefileDependency,
  .package(url: "https://github.com/Quick/Nimble.git", exact: "14.0.0"),
  .package(url: "https://github.com/apple/swift-crypto.git", exact: "4.5.0"),
]
var targets: [Target] = [
  .executableTarget(
    name: "lmd-maintenance",
    dependencies: [
      .product(name: "SwiftMkCore", package: swiftMakefilePackageName),
      .product(name: "Crypto", package: "swift-crypto", condition: .when(platforms: [.linux])),
    ],
    path: "lmd-maintenance"
  ),
  .testTarget(
    name: "LMDMaintenanceTests",
    dependencies: [
      "lmd-maintenance",
      .product(name: "SwiftMkCore", package: swiftMakefilePackageName),
      .product(name: "Nimble", package: "Nimble"),
    ],
    path: "MaintenanceTests"
  ),
]

#if os(macOS)
  products.append(.executable(name: "lmd-dev", targets: ["lmd-dev"]))
  dependencies.append(.package(path: repoRootURL.path))
  targets.append(contentsOf: [
    .executableTarget(
      name: "lmd-dev",
      dependencies: [
        .product(name: "SwiftMkCore", package: swiftMakefilePackageName),
        .product(name: "BrokerConfigKeys", package: repoRootPackageName),
        .product(
          name: "SwiftLMEmbed",
          package: repoRootPackageName,
          condition: .when(traits: ["ModelQuantization"])
        ),
      ],
      path: "lmd-dev"
    ),
    .testTarget(
      name: "LMDDevTests",
      dependencies: [
        "lmd-dev",
        .product(name: "SwiftMkCore", package: swiftMakefilePackageName),
        .product(name: "AppLogger", package: repoRootPackageName),
        .product(name: "Nimble", package: "Nimble"),
      ],
      path: "Tests"
    ),
  ])
#endif

let package = Package(
  name: "lmd-dev",
  platforms: [.macOS(.v26)],
  products: products,
  traits: [
    .trait(name: "ModelQuantization")
  ],
  dependencies: dependencies,
  targets: targets
)
