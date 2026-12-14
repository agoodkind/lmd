//
//  ClusterTiming.swift
//  SwiftLMRuntime
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "ClusterTiming")

public struct ClusterTiming: Codable, Sendable {
  public let peer: String
  public let startLayer: Int
  public let endLayerExclusive: Int
  public let setupMS: Double
  public private(set) var transport: ClusterTransport?
  public var ringSetupMS: Double?
  public private(set) var ringSentBytes: Int?
  public private(set) var promptComputeMS: Double = 0
  public private(set) var promptOverheadMS: Double = 0
  public private(set) var decodeComputeMS: Double = 0
  public private(set) var decodeOverheadMS: Double = 0
  public private(set) var decodeSteps = 0

  public init(
    assignment: LayerPartitionRequest.Assignment,
    setupMS: Double,
    transport: ClusterTransport? = nil
  ) {
    self.init(
      peer: assignment.peer,
      layers: assignment.startLayer..<assignment.endLayerExclusive,
      setupMS: setupMS,
      transport: transport
    )
  }

  public init(
    peer: String, layers: Range<Int>, setupMS: Double, transport: ClusterTransport?
  ) {
    self.peer = peer
    startLayer = layers.lowerBound
    endLayerExclusive = layers.upperBound
    self.setupMS = setupMS
    self.transport = transport
  }

  // Time outside the forward pass includes serialization, transfer and worker scheduling.
  public mutating func record(
    prompt: Bool,
    elapsedMS: Double,
    computeMS: Double,
    transfer: ClusterTransport.Transfer? = nil
  ) {
    let overhead = max(0, elapsedMS - computeMS)
    if let transfer {
      transport?.record(prompt: prompt, transfer: transfer, overheadMS: overhead)
    }
    if prompt {
      promptComputeMS = computeMS
      promptOverheadMS = overhead
    } else {
      decodeComputeMS += computeMS
      decodeOverheadMS += overhead
      decodeSteps += 1
    }
    let measuredPeer = peer
    log.debug("cluster.step_measured peer=\(measuredPeer, privacy: .public)")
  }

  public mutating func recordRing(
    prompt: Bool, computeMS: Double, sendMS: Double, sentBytes: Int
  ) {
    ringSentBytes = (ringSentBytes ?? 0) + sentBytes
    record(prompt: prompt, elapsedMS: computeMS + sendMS, computeMS: computeMS)
  }

  func predictedMS(layers: Int) -> Double {
    let ratio = Double(layers) / Double(endLayerExclusive - startLayer)
    let overhead =
      transport?.predictedOverheadMS(steps: decodeSteps)
      ?? (decodeOverheadMS / Double(decodeSteps))
    return decodeComputeMS * ratio / Double(decodeSteps) + overhead
  }
}
