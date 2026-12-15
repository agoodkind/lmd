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
  public struct RingTransfer: Codable, Sendable {
    public let sentBytes: Int
    public let receivedBytes: Int
    public let sendMS: Double
    /// A rank waits for earlier ranks to compute and send the activations.
    public let receiveWaitMS: Double
  }

  public let peer: String
  public let startLayer: Int
  public let endLayerExclusive: Int
  public let setupMS: Double
  public var workerPath: ClusterTransport.Path?
  public private(set) var transport: ClusterTransport?
  public var ringSetupMS: Double?
  public private(set) var ringSentBytes: Int?
  public private(set) var ringPrompt: RingTransfer?
  public private(set) var ringDecode: RingTransfer?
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
    prompt: Bool,
    computeMS: Double,
    sendMS: Double,
    sentBytes: Int,
    receiveWaitMS: Double = 0,
    receivedBytes: Int = 0,
    control: (transfer: ClusterTransport.Transfer, elapsedMS: Double)? = nil
  ) {
    let previous = prompt ? ringPrompt : ringDecode
    let total = RingTransfer(
      sentBytes: (previous?.sentBytes ?? 0) + sentBytes,
      receivedBytes: (previous?.receivedBytes ?? 0) + receivedBytes,
      sendMS: (previous?.sendMS ?? 0) + sendMS,
      receiveWaitMS: (previous?.receiveWaitMS ?? 0) + receiveWaitMS)
    if prompt {
      ringPrompt = total
    } else {
      ringDecode = total
    }
    ringSentBytes = (ringSentBytes ?? 0) + sentBytes
    if let control {
      let residual = max(0, control.elapsedMS - computeMS - sendMS - receiveWaitMS)
      transport?.record(prompt: prompt, transfer: control.transfer, overheadMS: residual)
    }
    // The placement estimate already counts the work that delayed this rank.
    record(prompt: prompt, elapsedMS: computeMS + sendMS, computeMS: computeMS)
  }

  func predictedMS(layers: Int) -> Double {
    let ratio = Double(layers) / Double(endLayerExclusive - startLayer)
    return decodeComputeMS * ratio / Double(decodeSteps) + predictedOverheadMS
  }

  var predictedOverheadMS: Double {
    guard let transport else { return decodeOverheadMS / Double(decodeSteps) }
    // Echoes measure the coordinator channel. MLX sends activations on a separate socket.
    return transport.predictedOverheadMS(steps: decodeSteps)
      + (ringDecode?.sendMS ?? 0) / Double(decodeSteps)
  }
}
