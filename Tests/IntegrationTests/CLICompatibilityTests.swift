//
//  CLICompatibilityTests.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-05-12.
//  Copyright © 2026, all rights reserved.
//
//  Verifies the single foreground CLI and the compatibility symlinks both
//  resolve to the expected help surfaces from staged release artifacts.
//

import Darwin
import Foundation
import Nimble
import Synchronization
import XCTest

final class CLICompatibilityTests: XCTestCase {
  func testClusterTerminationReapsWorkerDuringRingSetup() throws {
    let binary = try resolveBinary("lmd")
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let plan = directory.appendingPathComponent("peers.json")
    let request = """
      {"peers":[{"id":"a","availableBytes":1024},{"id":"b","availableBytes":1024}],
       "layerBytes":[1,1],"firstOverheadBytes":0,"lastOverheadBytes":0}
      """
    try Data(request.utf8).write(to: plan)

    // The first worker opens the FIFO for reading before it can report readiness.
    let fifo = directory.appendingPathComponent("config.json").path
    guard mkfifo(fifo, S_IRUSR | S_IWUSR) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    let process = Process()
    process.executableURL = binary
    process.arguments = [
      "cluster", "infer", plan.path, "--model", directory.path, "--ring", "--cpu", "1",
    ]
    let exited = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in exited.signal() }
    try process.run()
    defer {
      if process.isRunning {
        kill(process.processIdentifier, SIGKILL)
        process.waitUntilExit()
      }
    }
    let opened = DispatchSemaphore(value: 0)
    let writer = Mutex<FileHandle?>(nil)
    DispatchQueue.global().async {
      let handle = FileHandle(forWritingAtPath: fifo)
      writer.withLock { $0 = handle }
      opened.signal()
    }
    guard opened.wait(timeout: .now() + 5) == .success else {
      // Release the writer if the coordinator failed before launching a worker.
      let reader = open(fifo, O_RDONLY | O_NONBLOCK)
      if reader >= 0 { close(reader) }
      fail("The cluster worker did not open its checkpoint.")
      return
    }
    let handle = try XCTUnwrap(writer.withLock { $0 })
    let descriptor = handle.fileDescriptor
    guard fcntl(descriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    process.terminate()
    guard exited.wait(timeout: .now() + 5) == .success else {
      fail("SIGTERM did not stop the coordinator.")
      return
    }
    expect(process.terminationReason) == .exit
    expect(process.terminationStatus) == 128 + SIGTERM
    var byte: UInt8 = 0
    let written = Darwin.write(descriptor, &byte, 1)
    let writeError = errno
    try handle.close()
    expect(written) == -1
    expect(writeError) == EPIPE
  }

  func testRootHelpFromLmdBinary() throws {
    let binary = try resolveBinary("lmd")
    let result = try run(binary: binary, arguments: ["--help"])
    expect(result.status) == 0
    expect(result.output.contains("SUBCOMMANDS:") || result.output.contains("OVERVIEW:")) == true
  }

  func testTUICompatibilityLinkShowsTUIHelp() throws {
    let binary = try resolveBinary("lmd-tui")
    let result = try run(binary: binary, arguments: ["--help"])
    expect(result.status) == 0
    expect(result.output.contains("Launch the multi-tab TUI.")) == true
  }

  func testBenchCompatibilityLinkShowsBenchHelp() throws {
    let binary = try resolveBinary("lmd-bench")
    let result = try run(binary: binary, arguments: ["--help"])
    expect(result.status) == 0
    expect(result.output.contains("Run the benchmark orchestrator.")) == true
  }

  func testQACompatibilityLinkShowsQAHelp() throws {
    let binary = try resolveBinary("lmd-qa")
    let result = try run(binary: binary, arguments: ["--help"])
    expect(result.status) == 0
    expect(result.output.contains("Run the TUI QA harness.")) == true
  }

  private func run(binary: URL, arguments: [String]) throws -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = binary
    process.arguments = arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    try process.run()
    process.waitUntilExit()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    let output = String(data: data, encoding: .utf8) ?? ""
    return (process.terminationStatus, output)
  }

  private func resolveBinary(_ name: String) throws -> URL {
    let env = ProcessInfo.processInfo.environment
    if let override = env["LMD_BINARY_DIR"], !override.isEmpty {
      let candidate = URL(fileURLWithPath: override).appendingPathComponent(name)
      if FileManager.default.isExecutableFile(atPath: candidate.path) {
        return candidate
      }
    }

    let root = try repoRoot()
    let candidates = [
      root
        .appendingPathComponent("Products", isDirectory: true)
        .appendingPathComponent("Build", isDirectory: true)
        .appendingPathComponent("Release", isDirectory: true)
        .appendingPathComponent(name),
      root
        .appendingPathComponent(".build", isDirectory: true)
        .appendingPathComponent("release", isDirectory: true)
        .appendingPathComponent(name),
    ]
    for candidate in candidates where FileManager.default.isExecutableFile(atPath: candidate.path) {
      return candidate
    }
    throw XCTSkip("release binary not found for \(name). Run `make build` first.")
  }

  private func repoRoot() throws -> URL {
    var dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    while dir.path != "/" {
      if FileManager.default.fileExists(
        atPath: dir.appendingPathComponent("Package.swift").path
      ) {
        return dir
      }
      dir = dir.deletingLastPathComponent()
    }
    throw XCTSkip("could not locate Package.swift above \(#filePath)")
  }
}
