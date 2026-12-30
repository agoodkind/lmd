//
//  OrphanedModelProcessesTests.swift
//  LMDServeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Nimble
import XCTest

@testable import LMDServeSupport

final class OrphanedModelProcessesTests: XCTestCase {
  func testOnlyVisitsModelHelpersWithLaunchdAsParent() {
    let processes: [pid_t: (parent: pid_t, path: String)] = [
      0: (1, "/bin/SwiftLM"),
      1: (1, "/bin/SwiftLM"),
      20: (1, "/Application Support/lmd/SwiftLM"),
      21: (1, "/bin/lmd-model-host"),
      22: (10, "/bin/lmd-model-host"),
      23: (1, "/bin/OtherSwiftLM"),
      24: (1, "/bin/lmd-model-host-test"),
    ]
    var visited: [pid_t] = []
    OrphanedModelProcesses.visitAll(
      in: [0, 1, 20, 21, 22, 23, 24, 25],
      inspect: { processes[$0] },
      { pid, _ in visited.append(pid) }
    )
    expect(visited) == [21]
  }

  func testLibprocFindsTheTestProcess() {
    expect(OrphanedModelProcesses.children(of: getppid())).to(contain(getpid()))
    let info = OrphanedModelProcesses.processInfo(getpid())
    expect(info?.parent) == getppid()
    expect(info?.path.hasPrefix("/")) == true
  }
}
