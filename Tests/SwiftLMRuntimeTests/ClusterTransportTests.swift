//
//  ClusterTransportTests.swift
//  SwiftLMRuntimeTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMRuntime

final class ClusterTransportTests: XCTestCase {
  private func probe(_ durations: [Int]) throws -> ClusterTransport {
    var elapsed = Duration.zero
    var samples = durations.makeIterator()
    var lengths: [Int] = []
    let link = try ClusterTransport(
      path: .local,
      payload: Data(repeating: 1, count: ClusterTransport.probeBytes),
      now: { elapsed },
      exchange: { bytes in
        guard let delay = samples.next() else {
          throw LayerPartitionRequest.PlanningError.invalid("Unexpected probe.")
        }
        elapsed += .milliseconds(delay)
        lengths.append(bytes.count)
        return bytes
      }
    )
    expect(lengths) == [1, 1, 1, 1_048_576, 1_048_576, 1_048_576]
    return link
  }

  func testReportsMedianRoundTripsAndBidirectionalPayloadRate() throws {
    let link = try probe([3, 1, 2, 10, 20, 8])
    expect(link.roundTripMS) == 2
    expect(link.echoRoundTripMS) == 10
    expect(link.throughputMbps).to(beCloseTo(1_677.7216, within: 0.0001))
  }

  func testWorkerUsesAnExplicitSSHConfigWithoutChangingTheRemoteCommand() throws {
    let file = "/tmp/SSH aliases/config"
    let target = ["--", "studio", "lmd", "cluster", "worker"]
    let options = [
      "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes", "-oClearAllForwardings=yes",
    ]
    expect(try ClusterTransport.sshArguments(peer: "studio", configuration: file))
      == options + ["-F", file] + target
    expect(try ClusterTransport.sshArguments(peer: "studio", configuration: nil))
      == options + target
    for invalid in ["", "-p", "host arg"] {
      expect(try ClusterTransport.sshArguments(peer: invalid, configuration: file)).to(throwError())
    }
    expect(try ClusterTransport.sshArguments(peer: "studio", configuration: "")).to(throwError())
    let path = "/Volumes/Test/lmd"
    expect(try ClusterTransport.sshArguments(peer: "studio", configuration: nil, executable: path))
      == options + ["--", "studio", path, "cluster", "worker"]
    for executable in ["lmd", "/", "/bin/a b", "/bin/a&b", "/a\nb", "/bin/$HOME"] {
      expect {
        try ClusterTransport.sshArguments(
          peer: "studio", configuration: nil, executable: executable)
      }.to(throwError())
    }
  }

  func testModelPathsApplyOnlyToSelectedSSHWorkers() throws {
    let path = "/Users/other/Model Files/a=b"
    let paths = try ClusterTransport.modelPaths(["studio=\(path)"], sshPeers: ["studio", "mini"])
    expect(paths) == ["studio": path]
    for invalid in [
      ["studio"], ["studio="], ["studio=relative"], ["local=/a"], ["studio=/a", "studio=/b"],
    ] {
      expect(try ClusterTransport.modelPaths(invalid, sshPeers: ["studio"])).to(throwError())
    }
  }

  func testRejectsAChangedEcho() {
    var elapsed = Duration.zero
    expect(
      try ClusterTransport(
        path: .ssh,
        payload: Data(repeating: 1, count: ClusterTransport.probeBytes),
        now: { elapsed },
        exchange: { _ in
          elapsed += .milliseconds(1)
          return Data([255])
        }
      )
    ).to(throwError())
  }

  func testWorkerCountsTheBatchCommandOnceInDecodeTime() throws {
    var transport = try probe([1, 1, 1, 9, 9, 9])
    let worker = ClusterTransport.CodingTimes(
      encodingMS: 5, stepDecodingMS: 4, commandDecodingMS: 3)
    let transfer = ClusterTransport.Transfer(
      encodingMS: 1 + 2 + worker.encodingMS, decodingMS: 6 + worker.decodingMS)
    transport.record(prompt: false, transfer: transfer, overheadMS: 30)
    expect(transport.decode.encodingMS) == 8
    expect(transport.decode.decodingMS) == 13
    expect(transport.decode.transferAndSchedulingMS) == 9
    let single = ClusterTransport.CodingTimes(
      encodingMS: 5, stepDecodingMS: 4, commandDecodingMS: 0)
    expect(single.decodingMS) == 4
  }

  func testPlacementSeparatesJSONWorkAndChannelTimeFromCompute() throws {
    let request = LayerPartitionRequest(
      peers: [.init(id: "one", availableBytes: 4), .init(id: "two", availableBytes: 4)],
      layerBytes: [1, 1, 1, 1],
      firstOverheadBytes: 0,
      lastOverheadBytes: 0
    )
    let peers = try request.plan().assignments
    var timings = [
      ClusterTiming(assignment: peers[0], setupMS: 1, transport: try probe([1, 1, 1, 9, 9, 9])),
      ClusterTiming(assignment: peers[1], setupMS: 1, transport: try probe([9, 9, 9, 17, 17, 17])),
    ]
    let step = ClusterTransport.Transfer(
      sentBytes: 1_024,
      receivedBytes: 1_024,
      encodingMS: 2,
      decodingMS: 1
    )
    for index in timings.indices {
      timings[index].record(prompt: true, elapsedMS: 40, computeMS: 20, transfer: step)
      timings[index].record(prompt: false, elapsedMS: 25, computeMS: 10, transfer: step)
    }
    let data = try JSONEncoder().encode(timings)
    let measured = try JSONDecoder().decode([ClusterTiming].self, from: data)
    expect(measured[0].transport?.prompt.transferAndSchedulingMS) == 17
    expect(measured[0].transport?.decode.transferAndSchedulingMS) == 12
    expect(measured[0].decodeComputeMS) == 10
    expect(measured[0].predictedMS(layers: 2)).to(beCloseTo(14.0078, within: 0.0001))
    let adjusted = try request.plan(using: measured)
    expect(adjusted.assignments.map(\.usedBytes)) == [3, 1]
  }
}
