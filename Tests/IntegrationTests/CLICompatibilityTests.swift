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
  func testClusterInferReturnsAfterAWorkerRejectsItsCheckpoint() throws {
    let binary = try resolveBinary("lmd")
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    addTeardownBlock { try FileManager.default.removeItem(at: directory) }
    let plan = directory.appendingPathComponent("peers.json")
    let request = """
      {"peers":[{"id":"local","availableBytes":1024}],"layerBytes":[1],
       "firstOverheadBytes":0,"lastOverheadBytes":0}
      """
    try Data(request.utf8).write(to: plan)
    try Data("{}".utf8).write(to: directory.appendingPathComponent("config.json"))
    let result = try run(
      binary: binary,
      arguments: ["cluster", "infer", plan.path, "--model", directory.path, "--cpu", "1"])
    expect(result.status) != 0
    expect(result.output).to(contain("Provide model*.safetensors weights"))
    expect(result.output).to(contain("Worker local exited during setup."))
  }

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
        _ = exited.wait(timeout: .now() + 5)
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

  func testRingWorkerExitReapsRanksAndAllowsAReplacementCoordinator() throws {
    let variable = "LMD_TEST_RING_FIXTURE"
    guard let path = ProcessInfo.processInfo.environment[variable] else {
      throw XCTSkip("Set \(variable) to the reduced Qwen3.5 cluster checkpoint fixture.")
    }
    let fixture = URL(fileURLWithPath: path)
    let model = fixture.appendingPathComponent("fixture")
    let weights = model.appendingPathComponent("model.safetensors")
    let size = try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize
    let smallCheckpointLimit = 1_000_000
    guard let size, size > 0, size < smallCheckpointLimit else {
      throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: weights.path])
    }
    let binary = try resolveBinary("lmd")
    let arguments = [
      "cluster", "infer", fixture.appendingPathComponent("small-plan3.json").path,
      "--model", model.path, "--cpu", "--ring", "--batch", "--cluster-host", "--max-tokens", "8",
    ]
    let shortPrompt = (0..<192).map { ($0 * 31) % 250 + 3 }
    let independent = (0..<132).map { ($0 * 17) % 251 + 5 }
    let requests = [shortPrompt, independent]

    let failed = try RingSession(binary: binary, arguments: arguments)
    defer { failed.terminate() }
    let first = try failed.ready()
    let expected = try failed.complete(requests)
    expect(expected.count) == requests.count
    expect(expected.allSatisfy { !$0.generatedTokens.isEmpty }) == true
    try failed.interrupt(worker: first[1], pending: requests)
    let incomplete = try failed.nextLine()
    expect(incomplete == nil) == true
    try failed.wait()
    expect(failed.status) != 0
    for worker in first {
      let signalResult = kill(worker, 0)
      let signalError = errno
      expect(signalResult) == -1
      expect(signalError) == ESRCH
    }

    let replacement = try RingSession(binary: binary, arguments: arguments)
    defer { replacement.terminate() }
    let second = try replacement.ready()
    expect(Set(first).isDisjoint(with: second)) == true
    expect(try replacement.complete(requests)) == expected
    try replacement.finish()
    expect(replacement.status) == 0
  }

  func testClusterOptionsRequireAnInventoryAndGenerationRequiresOneInputMode() throws {
    let binary = try resolveBinary("lmd")
    let settings = [
      ["--cpu"], ["--ring"], ["--max-tokens", "1"], ["--stop-token", "2"],
      ["--ssh", "studio"], ["--ssh-config", "hosts"], ["--ssh-executable", "/bin/lmd"],
      ["--peer-model", "studio=/model"],
    ]
    for options in settings {
      let result = try run(binary: binary, arguments: ["load", "fixture"] + options)
      expect(result.status) != 0
      expect(result.output).to(contain("Provide --cluster"))
    }
    for options in [[], ["--batch", "1"]] {
      let result = try run(
        binary: binary, arguments: ["cluster", "generate", "fixture"] + options)
      expect(result.status) != 0
      expect(result.output).to(contain("Provide nonnegative prompt IDs"))
    }
  }

  func testClusterLoadBoundsInventoryAndRejectsSwiftLMOptionsBeforeConnecting() throws {
    let binary = try resolveBinary("lmd")
    let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    addTeardownBlock { try FileManager.default.removeItem(at: file) }
    let args = ["load", "fixture", "--cluster", file.path, "--cpu", "--max-tokens", "4"]
    let plan = """
      {"peers":[{"id":"studio","availableBytes":1024}],
       "layerBytes":[1],"firstOverheadBytes":0,"lastOverheadBytes":0}
      """
    let maximum = 32_768
    var data = Data(plan.utf8)
    data.append(Data(repeating: 32, count: maximum - data.count))
    try data.write(to: file)
    let rejected = ["--stop-token", "2", "--stop-token", "3", "--parallel", "2"]
    let incompatible = try run(binary: binary, arguments: args + rejected)
    expect(incompatible.status) != 0
    expect(incompatible.output).to(contain("separately from SwiftLM generation options"))

    data.append(32)
    try data.write(to: file)
    let oversized = try run(binary: binary, arguments: args)
    expect(oversized.status) != 0
    expect(oversized.output).to(contain("at most 32768 bytes"))

    try Data(#"{"assignments":[]}"#.utf8).write(to: file)
    let computedPlan = try run(binary: binary, arguments: args)
    expect(computedPlan.status) != 0
    expect(computedPlan.output).to(contain("lmd cluster inventory"))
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
    expect(result.output).to(contain("Run terminal or inference verification."))
  }

  func testInferenceQAListsSuitesWithoutARepositoryAndRejectsUnknownNames() throws {
    let binary = try resolveBinary("lmd")
    let command = ["qa", "inference", "--root", "/unavailable-inference-checkout"]
    let listed = try run(binary: binary, arguments: command + ["--list-suites"])
    expect(listed.status) == 0
    expect(Set(listed.output.split(separator: "\n").map(String.init)))
      == Set([
        "architectures", "cluster", "draft", "embeddings", "experts", "lifecycle", "media", "mtp",
        "speech",
      ])
    let invalid = try run(binary: binary, arguments: command + ["--suite", "unknown"])
    expect(invalid.status) != 0
    expect(invalid.output).to(contain("Select distinct suites"))
  }

  private func run(binary: URL, arguments: [String]) throws -> (status: Int32, output: String) {
    let process = Process()
    process.executableURL = binary
    process.arguments = arguments
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    let exited = DispatchSemaphore(value: 0)
    process.terminationHandler = { _ in exited.signal() }
    try process.run()
    guard exited.wait(timeout: .now() + 10) == .success else {
      if process.isRunning { kill(process.processIdentifier, SIGKILL) }
      throw POSIXError(.ETIMEDOUT)
    }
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

// MARK: - RingSession

private final class RingSession {
  private struct Readiness: Decodable {
    let workerPIDs: [Int32]
  }

  struct Reply: Decodable, Equatable {
    let generatedTokens: [Int32]
    let finishReason: String
  }

  private let process = Process()
  private let input = Pipe()
  private let output = Pipe()
  private let exited = DispatchSemaphore(value: 0)
  private let timeout = 30
  private let terminationGraceSeconds = 2
  private static let newline = UInt8(ascii: "\n")

  var status: Int32 { process.terminationStatus }

  init(binary: URL, arguments: [String]) throws {
    process.executableURL = binary
    process.currentDirectoryURL = binary.deletingLastPathComponent()
    process.arguments = arguments
    process.standardInput = input
    process.standardOutput = output
    process.terminationHandler = { [exited] _ in exited.signal() }
    guard fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    try process.run()
  }

  func ready() throws -> [Int32] {
    let line = try XCTUnwrap(nextLine(), "The Ring coordinator exited before reporting readiness.")
    let workers = try JSONDecoder().decode(Readiness.self, from: line).workerPIDs
    let ranks = 3
    guard workers.count == ranks,
      Set(workers).count == workers.count, workers.allSatisfy({ $0 > 1 })
    else { throw POSIXError(.EPROTO) }
    return workers
  }

  func complete(_ requests: [[Int]]) throws -> [Reply] {
    try submit(requests)
    let line = try XCTUnwrap(nextLine(), "The Ring coordinator exited before returning the batch.")
    return try JSONDecoder().decode([Reply].self, from: line)
  }

  func interrupt(worker: Int32, pending: [[Int]]) throws {
    guard kill(worker, SIGSTOP) == 0 else {
      throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
    }
    do {
      try submit(pending)
      guard kill(worker, SIGKILL) == 0 else {
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
    } catch {
      kill(worker, SIGCONT)
      throw error
    }
  }

  private func submit(_ requests: [[Int]]) throws {
    var line = try JSONEncoder().encode(requests)
    line.append(Self.newline)
    try input.fileHandleForWriting.write(contentsOf: line)
  }

  func nextLine() throws -> Data? {
    let reader = output.fileHandleForReading
    var descriptor = pollfd(fd: reader.fileDescriptor, events: Int16(POLLIN), revents: 0)
    let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(timeout) * NSEC_PER_SEC
    var line = Data()
    while true {
      let now = DispatchTime.now().uptimeNanoseconds
      guard now < deadline else { throw POSIXError(.ETIMEDOUT) }
      let milliseconds = max(1, (deadline - now) / NSEC_PER_MSEC)
      let result = poll(&descriptor, 1, Int32(milliseconds))
      if result == 0 { throw POSIXError(.ETIMEDOUT) }
      if result < 0 {
        if errno == EINTR { continue }
        throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
      }
      guard let byte = try reader.read(upToCount: 1)?.first else {
        guard line.isEmpty else { throw POSIXError(.EPROTO) }
        return nil
      }
      if byte == Self.newline { return line }
      line.append(byte)
    }
  }

  func finish() throws {
    try input.fileHandleForWriting.close()
    try wait()
  }

  func wait() throws {
    guard exited.wait(timeout: .now() + .seconds(timeout)) == .success else {
      throw POSIXError(.ETIMEDOUT)
    }
  }

  func terminate() {
    guard process.isRunning else { return }
    process.terminate()
    if exited.wait(timeout: .now() + .seconds(terminationGraceSeconds)) == .timedOut {
      kill(process.processIdentifier, SIGKILL)
      _ = exited.wait(timeout: .now() + .seconds(terminationGraceSeconds))
    }
  }
}
