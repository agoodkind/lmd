//
//  ChildProcessIdentityTests.swift
//  SwiftLMCoreTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Nimble
import XCTest

@testable import SwiftLMCore

final class ChildProcessIdentityTests: XCTestCase {
  func testChildLookupChecksParentBeforeReusingPID() throws {
    let children = ChildProcessIdentity.children(of: getppid())
    let child = try XCTUnwrap(children.first { $0.pid == getpid() })
    expect(child.isCurrent(parent: getppid())) == true
    expect(child.isCurrent(parent: getpid())) == false
    expect(child.orphanedModelName(executables: ["/opt/SwiftLM"])) == nil
  }

  func testReaperRequiresConfiguredPathAndExactHelperName() {
    let executables: Set<String> = [
      "/opt/Local Models/SwiftLM", "/opt/lmd-model-host", "/usr/bin/true",
    ]
    func match(_ path: String) -> String? {
      ChildProcessIdentity.modelName(at: path, executables: executables)
    }
    expect(match("/opt/Local Models/SwiftLM")) == "SwiftLM"
    expect(match("/opt/lmd-model-host")) == "lmd-model-host"
    expect(match("/other/SwiftLM")) == nil
    expect(match("/other/lmd-model-host")) == nil
    expect(match("/usr/bin/true")) == nil
  }
}
