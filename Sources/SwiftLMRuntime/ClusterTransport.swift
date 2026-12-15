//
//  ClusterTransport.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ClusterTransport")

/// Echo probes use the same framed byte stream as model requests. They exclude
/// JSON processing and model execution but include process and transport scheduling.
public struct ClusterTransport: Codable, Sendable {
  public enum Path: String, Codable, Sendable {
    case local
    case ssh
  }

  public static func sshArguments(
    peer: String, configuration: String?, executable: String? = nil
  ) throws -> [String] {
    guard !peer.isEmpty, !peer.hasPrefix("-"),
      peer.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || ".-_:@".contains($0)) })
    else { throw LayerPartitionRequest.PlanningError.invalid("Specify an SSH host or alias.") }
    var arguments = [
      "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oClearAllForwardings=yes",
    ]
    if let configuration {
      guard !configuration.isEmpty else {
        throw LayerPartitionRequest.PlanningError.invalid("Provide an SSH configuration path.")
      }
      arguments += ["-F", configuration]
    }
    var command = "lmd"
    if let executable {
      guard executable.hasPrefix("/"), !executable.hasSuffix("/"),
        executable.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "/._-+".contains($0)) }
        )
      else {
        throw LayerPartitionRequest.PlanningError.invalid(
          "Use an absolute SSH executable path without spaces or shell operators.")
      }
      command = executable
    }
    return arguments + ["--", peer, command, "cluster", "worker"]
  }

  public static func modelPaths(_ overrides: [String], sshPeers: Set<String>) throws
    -> [String: String]
  {
    var paths: [String: String] = [:]
    for value in overrides {
      guard let separator = value.firstIndex(of: "=") else {
        throw LayerPartitionRequest.PlanningError.invalid("Use --peer-model host=/path/to/model.")
      }
      let host = String(value[..<separator])
      let directory = String(value[value.index(after: separator)...])
      guard sshPeers.contains(host), directory.hasPrefix("/"), !directory.utf8.contains(0) else {
        throw LayerPartitionRequest.PlanningError.invalid(
          "Use an SSH peer and an absolute path for --peer-model.")
      }
      guard paths[host] == nil else {
        throw LayerPartitionRequest.PlanningError.invalid("Specify one model path for \(host).")
      }
      paths[host] = directory
    }
    return paths
  }

  public static let probeBytes = 1_048_576
  public static let repetitions = 3
  public static let probeSizes =
    Array(repeating: 1, count: repetitions) + Array(repeating: probeBytes, count: repetitions)

  public let path: Path
  public let roundTripMS: Double
  public let echoRoundTripMS: Double
  public let echoBytesPerDirection: Int
  public let throughputMbps: Double
  public private(set) var prompt = Transfer()
  public private(set) var decode = Transfer()

  public struct CodingTimes: Codable, Sendable {
    public let encodingMS: Double
    public let decodingMS: Double

    public init(encodingMS: Double, stepDecodingMS: Double, commandDecodingMS: Double) {
      self.encodingMS = encodingMS
      decodingMS = commandDecodingMS + stepDecodingMS
    }
  }

  public struct Transfer: Codable, Sendable {
    public private(set) var sentBytes = 0
    public private(set) var receivedBytes = 0
    public private(set) var encodingMS = 0.0
    public private(set) var decodingMS = 0.0
    public private(set) var transferAndSchedulingMS = 0.0

    public init(
      sentBytes: Int = 0,
      receivedBytes: Int = 0,
      encodingMS: Double = 0,
      decodingMS: Double = 0
    ) {
      self.sentBytes = sentBytes
      self.receivedBytes = receivedBytes
      self.encodingMS = encodingMS
      self.decodingMS = decodingMS
    }

    mutating func add(_ step: Transfer, overheadMS: Double) {
      sentBytes += step.sentBytes
      receivedBytes += step.receivedBytes
      encodingMS += step.encodingMS
      decodingMS += step.decodingMS
      transferAndSchedulingMS += max(0, overheadMS - step.encodingMS - step.decodingMS)
    }
  }

  public init(
    path: Path,
    payload: Data,
    now: () -> Duration,
    exchange: (Data) throws -> Data
  ) throws {
    guard payload.count == Self.probeBytes else {
      throw LayerPartitionRequest.PlanningError.invalid("Unexpected cluster probe size.")
    }
    var small: [Double] = []
    var large: [Double] = []
    let ping = Data([0])
    for size in Self.probeSizes {
      let request = size == 1 ? ping : payload
      let start = now()
      let reply = try exchange(request)
      let elapsed = (now() - start) / .milliseconds(1)
      guard reply == request, elapsed > 0, elapsed.isFinite else {
        throw LayerPartitionRequest.PlanningError.invalid("Invalid cluster echo or elapsed time.")
      }
      if size == 1 {
        small.append(elapsed)
      } else {
        large.append(elapsed)
      }
    }
    let halves = 2
    let middle = Self.repetitions / halves
    self.path = path
    roundTripMS = small.sorted()[middle]
    echoRoundTripMS = large.sorted()[middle]
    echoBytesPerDirection = payload.count
    let bitsPerByte = 8.0
    let directions = 2.0
    let kilobitsPerMegabit = 1_000.0
    throughputMbps =
      Double(payload.count) * directions * bitsPerByte / echoRoundTripMS / kilobitsPerMegabit
    log.info("cluster.transport_measured path=\(path.rawValue, privacy: .public)")
  }

  mutating func record(prompt isPrompt: Bool, transfer: Transfer, overheadMS: Double) {
    if isPrompt {
      prompt.add(transfer, overheadMS: overheadMS)
    } else {
      decode.add(transfer, overheadMS: overheadMS)
    }
  }

  /// Fit a straight line between the two echo sizes. Both samples already include
  /// a round trip. Add JSON work separately and count the channel latency once.
  func predictedOverheadMS(steps: Int) -> Double {
    guard steps > 0, echoBytesPerDirection > 1, roundTripMS > 0, echoRoundTripMS > 0,
      decode.encodingMS >= 0, decode.decodingMS >= 0, decode.sentBytes > 0, decode.receivedBytes > 0
    else { return .nan }
    let directions = 2.0
    let payload = (Double(decode.sentBytes) + Double(decode.receivedBytes)) / Double(steps)
    let span = directions * Double(echoBytesPerDirection - 1)
    let slope = max(0, echoRoundTripMS - roundTripMS) / span
    let wire = roundTripMS + max(0, payload - directions) * slope
    return wire + (decode.encodingMS + decode.decodingMS) / Double(steps)
  }
}
