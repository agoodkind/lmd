//
//  ClusterLoadArguments.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import SwiftLMCore
import SwiftLMRuntime

private let log = AppLogger.logger(category: "ClusterLoadArguments")

struct ClusterLoadArguments: ParsableArguments {
  @Option(help: "Keep workers running for this model. Supply the JSON from lmd cluster inventory.")
  var cluster: String?

  @Option(help: "Limit generated tokens per cluster prompt. The default is 1.")
  var maxTokens: Int?

  @Option(help: "Stop before this token ID. Repeat for additional IDs.")
  var stopToken: [Int32] = []

  @Flag(help: "Run MLX on the CPU on every peer.")
  var cpu = false

  @Flag(help: "Exchange activations over TCP Ring between local workers.")
  var ring = false

  @Option(help: "Run this inventory peer over SSH. Repeat for each remote peer.")
  var ssh: [String] = []

  @Option(help: "Use this SSH configuration file for the remote workers.")
  var sshConfig: String?

  @Option(help: "Use this absolute lmd path on the remote workers.")
  var sshExecutable: String?

  @Option(help: "Set an SSH peer's checkpoint path. Repeat host=/path for each peer.")
  var peerModel: [String] = []

  func validate() throws {
    if cluster == nil,
      cpu || ring || !ssh.isEmpty || sshConfig != nil || sshExecutable != nil
        || !peerModel.isEmpty || maxTokens != nil || !stopToken.isEmpty
    {
      throw ValidationError("Provide --cluster with an inventory file to use cluster options.")
    }
  }

  func options() throws -> ClusterLoadOptions? {
    guard let cluster else { return nil }
    let data = try inventory(at: URL(fileURLWithPath: cluster))
    let path = try sshConfig.map { value in
      let file = URL(fileURLWithPath: value).standardizedFileURL.resolvingSymlinksInPath()
      guard try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true,
        FileManager.default.isReadableFile(atPath: file.path)
      else { throw ValidationError("Provide a readable --ssh-config file.") }
      return file.path
    }
    return ClusterLoadOptions(
      plan: data,
      cpu: cpu,
      ring: ring,
      ssh: ssh,
      sshConfig: path,
      sshExecutable: sshExecutable,
      peerModel: peerModel,
      maxTokens: maxTokens ?? 1,
      stopToken: stopToken)
  }

  private func inventory(at file: URL) throws -> Data {
    let signposter = AppLogger.signposter(category: "Performance")
    let interval = signposter.beginInterval("ClusterInventoryRead", id: signposter.makeSignpostID())
    defer { signposter.endInterval("ClusterInventoryRead", interval) }
    let limit = ClusterLoadOptions.maximumPlanBytes
    let info = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard info.isRegularFile == true, let size = info.fileSize, (1...limit).contains(size) else {
      throw ValidationError("Provide a nonempty --cluster file of at most \(limit) bytes.")
    }
    let handle = try FileHandle(forReadingFrom: file)
    defer {
      do {
        try handle.close()
      } catch {
        log.error("cluster.inventory_close_failed path=\(file.path, privacy: .public)")
      }
    }
    guard let data = try handle.read(upToCount: limit + 1), data.count == size else {
      throw ValidationError("The cluster inventory changed or could not be read in full.")
    }
    do {
      _ = try JSONDecoder().decode(LayerPartitionRequest.self, from: data)
    } catch {
      throw ValidationError("Use the JSON from lmd cluster inventory as the --cluster file.")
    }
    log.debug("cluster.inventory_read bytes=\(data.count, privacy: .public)")
    return data
  }
}
