//
//  ClusterLoadOptions.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ClusterLoadOptions")

public struct ClusterLoadOptions: Codable, Equatable, Sendable {
  // Leave room for Base64, the remaining host arguments and the inherited environment.
  public static let maximumPlanBytes = 32_768
  public static let maximumArgumentBytes = 65_536
  public static let maximumLineBytes = 104_857_600
  public static let retainedPromptCount = 2

  /// Ring workers alternate complete steps between two sessions. Other transports can
  /// run a different request on each rank during one pipeline stage.
  public static func sessionLimit(ranks: Int, ring: Bool) -> Int {
    let ringSessions = 2
    return ring ? min(ranks, ringSessions) : ranks
  }

  public let plan: Data
  public let cpu: Bool
  public let ring: Bool
  public let ssh: [String]
  public let sshConfig: String?
  public let sshExecutable: String?
  public let peerModel: [String]
  public let maxTokens: Int
  public let stopToken: [Int32]

  public init(
    plan: Data,
    cpu: Bool = false,
    ring: Bool = false,
    ssh: [String] = [],
    sshConfig: String? = nil,
    sshExecutable: String? = nil,
    peerModel: [String] = [],
    maxTokens: Int = 1,
    stopToken: [Int32] = []
  ) {
    self.plan = plan
    self.cpu = cpu
    self.ring = ring
    self.ssh = ssh
    self.sshConfig = sshConfig
    self.sshExecutable = sshExecutable
    self.peerModel = peerModel
    self.maxTokens = maxTokens
    self.stopToken = stopToken
  }

  /// Reserve decimal digits and one separator per generated ID. The host also checks
  /// the complete encoded line, including timing data and the JSON envelope.
  public var maximumBatchSize: Int {
    guard maxTokens > 0 else { return 0 }
    let tokenBytes = String(Int32.max).utf8.count + 1
    return Self.maximumLineBytes / tokenBytes / maxTokens
  }

  private enum CodingKeys: String, CodingKey {
    case plan
    case cpu
    case ring
    case ssh
    case sshConfig = "ssh_config"
    case sshExecutable = "ssh_executable"
    case peerModel = "peer_model"
    case maxTokens = "max_tokens"
    case stopToken = "stop_token"
  }
}

// MARK: - ChatLoadOptions

extension ChatLoadOptions {
  private struct InvalidCluster: LocalizedError {
    let errorDescription: String?

    init(_ message: String) { errorDescription = message }
  }

  public func validateCluster() throws {
    guard let cluster else { return }
    guard self == ChatLoadOptions(cluster: cluster) else {
      throw InvalidCluster("Load a cluster separately from SwiftLM generation options.")
    }
    guard !cluster.plan.isEmpty, cluster.plan.count <= ClusterLoadOptions.maximumPlanBytes,
      !cluster.plan.contains(0), String(data: cluster.plan, encoding: .utf8) != nil
    else { throw InvalidCluster("Provide a UTF-8 cluster inventory of at most 32 KiB.") }
    guard cluster.maximumBatchSize > 0, cluster.stopToken.allSatisfy({ $0 >= 0 }) else {
      throw InvalidCluster("Use a positive output limit that fits one line and valid stop tokens.")
    }
    guard !cluster.ring || cluster.ssh.isEmpty else {
      throw InvalidCluster("Use only local workers for TCP Ring.")
    }
    if cluster.ssh.isEmpty {
      guard cluster.sshConfig == nil, cluster.sshExecutable == nil, cluster.peerModel.isEmpty else {
        throw InvalidCluster("Select an SSH worker before setting an SSH path.")
      }
    }
    if let path = cluster.sshConfig, !path.hasPrefix("/") || path.utf8.contains(0) {
      throw InvalidCluster("Provide an absolute SSH configuration path.")
    }
    let encoded = try JSONEncoder().encode(self)
    guard encoded.count <= ClusterLoadOptions.maximumArgumentBytes else {
      throw InvalidCluster("Keep the encoded cluster load options within 64 KiB.")
    }
    log.debug("cluster.options_validated bytes=\(encoded.count, privacy: .public)")
  }
}

// MARK: - ClusterReady

public struct ClusterReady: Codable, Sendable {
  public let contextLength: Int
  public let vocabularySize: Int
  public let workerPIDs: [Int32]

  public init(contextLength: Int, vocabularySize: Int, workerPIDs: [Int32]) {
    self.contextLength = contextLength
    self.vocabularySize = vocabularySize
    self.workerPIDs = workerPIDs
  }
}
