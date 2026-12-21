//
//  InferenceClusterChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceClusterChecks")

struct InferenceClusterChecks {
  let context: InferenceContext
  let broker: InferenceBroker

  private static let ranks = 3
  private static let outputTokens = 8
  private static let samples = 4
  private static let inputLimit = 1_000_000
  private static let width = 64
  private static let prefixCount = 192
  private static let independentCount = 132
  private static let prefixRecipe = (stride: 31, modulus: 250, offset: 3)
  private static let independentRecipe = (stride: 17, modulus: 251, offset: 5)
  private static let edits = "edit-tokens.json"
  private static let batchCount = 2
  private static let minimumKeyFields = 2
  private static let lineFeed: UInt8 = 10
  private let transportPrefix = "cluster"
  private var binary: URL { broker.products.appendingPathComponent("lmd") }
  private var fixture: URL { context.fixtures.appendingPathComponent("cluster") }
  private var checkpoint: URL { fixture.appendingPathComponent("fixture") }

  private struct Transport {
    let label: String
    var flags: [String] = []
    var plan: URL?
  }

  func run() throws {
    try validateFixture()
    let recipe = Self.prefixRecipe
    let other = Self.independentRecipe
    let prefix = (0..<Self.prefixCount).map { position in
      (position * recipe.stride) % recipe.modulus + recipe.offset
    }
    let independent = (0..<Self.independentCount).map { position in
      (position * other.stride) % other.modulus + other.offset
    }
    let editTokens = try Data(contentsOf: fixture.appendingPathComponent(Self.edits))
    let suffixes = try JSONDecoder().decode([[Int]].self, from: editTokens)
    try context.require(suffixes.count == Self.batchCount, "Provide two cluster prompt suffixes.")
    let batches = [[prefix, independent], [prefix + suffixes[0], independent + suffixes[1]]]
    let prompts = try writePrompts(batches)
    let baseline = try infer(
      .init(label: "serial", plan: plan(1)), flags: ["--batch"], input: prompts)
    let ssh = try sshTransport()
    for transport in [Transport(label: "local"), Transport(label: "ring", flags: ["--ring"]), ssh] {
      let actual = try infer(transport, flags: ["--batch"], input: prompts)
      try compareBatches(actual, reference: baseline, transport: transport.label)
    }
    let first = try baseline.firstValue().dArray().firstValue()
    try compareTransfers(prefix.map(String.init), reference: first)
    try checkCheckpointMismatch(ssh, tokens: prefix.map(String.init))
    try InferenceIntegration.test(
      "testRingWorkerExitReapsRanksAndAllowsAReplacementCoordinator",
      context: context,
      broker: broker,
      environment: ["LMD_TEST_RING_FIXTURE": fixture.path, "LMD_BINARY_DIR": broker.products.path])
  }

  private func plan(_ ranks: Int) -> URL {
    fixture.appendingPathComponent("small-plan\(ranks).json")
  }

  private func validateFixture() throws {
    let weights = checkpoint.appendingPathComponent("model.safetensors")
    let size = try weights.resourceValues(forKeys: [.fileSizeKey]).fileSize
    let config = try JSONDecoder().decode(
      JSONValue.self, from: Data(contentsOf: checkpoint.appendingPathComponent("config.json")))
    guard let size, size > 0, size < Self.inputLimit,
      try config.dString("model_type") == "qwen3_5_text",
      try config.dInt("hidden_size") == Self.width,
      try config.dInt("num_hidden_layers") == Self.samples
    else { throw InferenceFailure("Use the reduced four-layer Qwen3.5 cluster checkpoint.") }
  }

  private func writePrompts(_ prompts: [[[Int]]]) throws -> URL {
    log.debug("inference.cluster_prompt_count count=\(prompts.count, privacy: .public)")
    let path = context.evidence.appendingPathComponent("prompts.jsonl")
    var payload = Data()
    for batch in prompts {
      try payload.append(JSONEncoder().encode(batch))
      payload.append(Data("\n".utf8))
    }
    try payload.write(to: path)
    return path
  }

  private func sshTransport() throws -> Transport {
    log.debug("inference.cluster_ssh_preparing")
    var fields = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: plan(Self.ranks)))
      .dMap()
    let peers = try JSONValue.object(fields).dList("peers")
    var count = 0
    fields["peers"] = .array(
      try peers.map { peer in
        guard try peer.dString("id") == "loopback" else { return peer }
        count += 1
        var row = try peer.dMap()
        row["id"] = .string("localhost")
        return .object(row)
      })
    try context.require(count == 1, "The cluster fixture requires one loopback peer.")
    let path = context.evidence.appendingPathComponent("loopback-plan.json")
    try JSONEncoder().encode(JSONValue.object(fields)).write(to: path)
    let key = try String(contentsOfFile: "/etc/ssh/ssh_host_ed25519_key.pub", encoding: .utf8)
    let parts = key.split(whereSeparator: \.isWhitespace)
    guard parts.first == "ssh-ed25519", parts.count >= Self.minimumKeyFields else {
      throw InferenceFailure("The cluster fixture requires a local ED25519 SSH host key.")
    }
    let hosts = context.evidence.appendingPathComponent("known_hosts")
    try Data("localhost \(parts[0]) \(parts[1])\n".utf8).write(to: hosts)
    let config = context.evidence.appendingPathComponent("ssh_config")
    try Data(
      """
      Host localhost
        UserKnownHostsFile "\(hosts.path)"
      Host *
        Include ~/.ssh/config
      """.utf8
    ).write(to: config)
    for file in [hosts, config] {
      try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
    return Transport(
      label: "ssh-loopback",
      flags: ["--ssh", "localhost", "--ssh-config", config.path, "--ssh-executable", binary.path],
      plan: path)
  }

  private func infer(
    _ transport: Transport, flags: [String], input: URL? = nil, expectedError: String? = nil
  ) throws -> [JSONValue] {
    let label = "\(transportPrefix)-\(transport.label)"
    let stdout = context.evidence.appendingPathComponent("\(label).jsonl")
    let stderr = context.evidence.appendingPathComponent("\(label).stderr")
    let arguments =
      [
        "cluster", "infer", (transport.plan ?? plan(Self.ranks)).path, "--model", checkpoint.path,
        "--cpu", "--max-tokens", String(Self.outputTokens),
      ] + transport.flags + flags
    try JSONEncoder().encode(arguments).write(
      to: context.evidence.appendingPathComponent("\(label)-arguments.json"))
    let process = InferenceProcess.configured(binary, arguments, directory: broker.products)
    let out = try openOutput(stdout)
    let err = try openOutput(stderr)
    let stdin = try input.map { try FileHandle(forReadingFrom: $0) }
    defer {
      InferenceProcess.close(out)
      InferenceProcess.close(err)
      if let stdin { InferenceProcess.close(stdin) }
    }
    process.standardInput = stdin ?? .nullDevice
    process.standardOutput = out
    process.standardError = err
    try InferenceProcess.wait(process)
    let data = try Data(contentsOf: stdout)
    if let expectedError {
      let failure = try String(contentsOf: stderr, encoding: .utf8)
      try context.require(
        process.terminationStatus != 0 && data.isEmpty && failure.contains(expectedError),
        "The cluster accepted a different checkpoint on one peer.")
      return []
    }
    try context.require(process.terminationStatus == 0, "Cluster failed. See \(stderr.path).")
    log.info("inference.cluster_replied mode=\(transport.label, privacy: .public)")
    return try data.split(separator: Self.lineFeed).map { line in
      try JSONDecoder().decode(JSONValue.self, from: Data(line))
    }
  }

  private func openOutput(_ url: URL) throws -> FileHandle {
    log.debug("inference.cluster_output path=\(url.path, privacy: .public)")
    try Data().write(to: url)
    return try FileHandle(forWritingTo: url)
  }

  private func compare(_ actual: JSONValue, reference: JSONValue) throws {
    for key in ["generatedTokens", "finishReason"] {
      let matches = try actual.dField(key) == reference.dField(key)
      try context.require(matches, "Cluster output changed the serial \(key).")
    }
  }

  private func compareBatches(_ actual: [JSONValue], reference: [JSONValue], transport: String)
    throws
  {
    try context.require(
      actual.count == Self.batchCount && actual.count == reference.count, "Expected two batches.")
    for (index, batch) in actual.enumerated() {
      let replies = try batch.dArray()
      let serial = try reference[index].dArray()
      try context.require(
        replies.count == Self.batchCount && replies.count == serial.count, "Expected two requests.")
      for (reply, expected) in zip(replies, serial) {
        try compare(reply, reference: expected)
        try checkRanks(reply.dList("timings"), transport: transport)
      }
    }
    let warm = try actual[1].dArray()
    for (reply, count) in zip(warm, [Self.prefixCount, Self.independentCount]) {
      let reused = try reply.dInt("cachedTokens")
      try context.require(reused >= count - 1, "Cluster did not restore an extended prefix.")
    }
  }

  private func checkRanks(_ timings: [JSONValue], transport: String) throws {
    try context.require(timings.count == Self.ranks, "Expected three cluster ranks.")
    if transport == "ring" {
      let sent = try timings.dropLast().allSatisfy { try $0.dInt("ringSentBytes") > 0 }
      try context.require(sent, "Both sending ranks must transfer activations.")
    }
    if transport == "ssh-loopback" {
      let peers = try timings.filter { try $0.dString("peer") == "localhost" }
      try context.require(peers.count == 1, "Expected one SSH loopback rank.")
    }
  }

  private func compareTransfers(_ tokens: [String], reference: JSONValue) throws {
    let transfer = try infer(
      .init(label: "ring-local-decode"), flags: ["--ring", "--local-decode"] + tokens
    ).firstValue()
    try compare(transfer, reference: reference)
    let transferred = try transfer.dInt("transferredCacheBytes")
    let steps = try transfer.dField("localDecodeTiming").dInt("decodeSteps")
    try context.require(
      transferred > 0 && steps > 0, "Ring did not restore state to local decoding.")
    let balance = try infer(
      .init(label: "ring-rebalanced"),
      flags: [
        "--ring", "--rebalance-from",
        context.evidence.appendingPathComponent("cluster-ring.jsonl").path,
      ]
        + tokens
    ).firstValue()
    try compare(balance, reference: reference)
    let usedSamples = try balance.dField("rebalance").dInt("samples")
    try context.require(usedSamples == Self.samples, "Ring did not use all four decode samples.")
  }

  private func checkCheckpointMismatch(_ ssh: Transport, tokens: [String]) throws {
    log.debug("inference.cluster_checkpoint_mismatch_started")
    let changed = context.evidence.appendingPathComponent("changed-checkpoint")
    try FileManager.default.createDirectory(at: changed, withIntermediateDirectories: false)
    try FileManager.default.copyItem(
      at: checkpoint.appendingPathComponent("config.json"),
      to: changed.appendingPathComponent("config.json"))
    var bytes = try Data(contentsOf: checkpoint.appendingPathComponent("model.safetensors"))
    let offset = bytes.count - MemoryLayout<Float>.size
    try context.require(offset >= 0, "The cluster checkpoint has incomplete weights.")
    bytes[offset] ^= 1
    try bytes.write(to: changed.appendingPathComponent("model.safetensors"))
    _ = try infer(
      .init(label: "ssh-mismatched-checkpoint", flags: ssh.flags, plan: ssh.plan),
      flags: ["--peer-model", "localhost=\(changed.path)"] + tokens,
      expectedError: "Use the same model and generation settings on every peer.")
  }
}

// MARK: - JSONValue

extension JSONValue {
  func dArray() throws -> [JSONValue] {
    guard case .array(let values) = self else {
      throw InferenceFailure("Expected a cluster result array.")
    }
    return values
  }
}

// MARK: - Array

extension Array where Element == JSONValue {
  func firstValue() throws -> JSONValue {
    guard let first else { throw InferenceFailure("The cluster returned an empty result.") }
    return first
  }
}
