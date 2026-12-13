//
//  BuildStampsTests.swift
//  LMDDevTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Nimble
import XCTest

@testable import lmd_dev

final class BuildStampsTests: XCTestCase {
  func testMetalVersionIdentifiesCompilerAcrossInstallations() {
    let version = "Apple metal version 32023.922 (metalfe-32023.922.4)"
    let firstInstallation = "\(version)\nInstalledDir: /mnt/first/Metal.xctoolchain"
    let secondInstallation = "\(version)\nInstalledDir: /mnt/second/Metal.xctoolchain"
    let updatedCompiler = "Apple metal version 32023.923 (metalfe-32023.923.1)"

    expect(DevTool.metalVersion(from: firstInstallation)) == version
    expect(DevTool.metalVersion(from: secondInstallation)) == version
    expect(DevTool.metalVersion(from: updatedCompiler)) == updatedCompiler
    expect(DevTool.metalVersion(from: "InstalledDir: /mnt/first/Metal.xctoolchain")) == nil
  }
}
