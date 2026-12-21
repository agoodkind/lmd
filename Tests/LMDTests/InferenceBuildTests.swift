//
//  InferenceBuildTests.swift
//  LMDTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd

final class InferenceBuildTests: XCTestCase {
  func testRunKeepsTheBrokerAndItsDependenciesWhenTheCheckoutIsRebuilt() throws {
    let files = FileManager.default
    let root = files.temporaryDirectory.appending(component: UUID().uuidString)
    let source = root.appending(path: "Products/Build/Debug")
    let work = root.appending(component: "run")
    try files.createDirectory(
      at: source.appending(component: "swiftlm"), withIntermediateDirectories: true)
    addTeardownBlock { try FileManager.default.removeItem(at: root) }
    try files.createDirectory(at: work, withIntermediateDirectories: false)
    let paths = ["lmd-serve", "lmd-model-host", "swiftlm/SwiftLM", "swiftlm/default.metallib"]
    for path in paths {
      try Data(path.utf8).write(to: source.appending(path: path))
    }

    let build = try InferenceBuild(root: root, work: work, configuration: "Debug")
    try files.removeItem(at: source)
    for path in paths {
      expect(try Data(contentsOf: build.products.appending(path: path))) == Data(path.utf8)
    }
  }
}
