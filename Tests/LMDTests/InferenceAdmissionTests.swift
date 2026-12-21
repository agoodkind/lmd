//
//  InferenceAdmissionTests.swift
//  LMDTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-19.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import lmd

final class InferenceAdmissionTests: XCTestCase {
  private let gib = InferenceProcess.bytesPerGiB
  private let checkpoint = InferenceCheckpoint(
    repo: "org/model",
    revision: "abc",
    role: "embedding",
    wave: "A",
    pairsWith: [],
    quantization: "bfloat16",
    sizeBytes: 1_024,
    localPath: "/models/org/model",
    status: InferenceCheckpoint.downloadedStatus,
    note: "")

  private func decide(
    exists: Bool = true,
    estimateGiB: Int64? = 4,
    pressure: UInt32 = InferenceProcess.normalPressure
  ) -> InferenceAdmission {
    InferenceAdmission.decide(
      checkpoint: checkpoint,
      pathExists: exists,
      estimateBytes: estimateGiB.map { $0 * gib },
      memory: .init(availableBytes: 30 * gib, pressureLevel: pressure),
      reserveBytes: 20 * gib)
  }

  func testAdmitsLoadThatLeavesTheReserve() {
    expect(self.decide().admitted) == true
    expect(self.decide(estimateGiB: 10).admitted) == true
  }

  func testRefusesLoadThatWouldConsumeTheReserve() {
    expect(self.decide(estimateGiB: 11).blockingLimit) == .reserve
  }

  func testMissingPathAndPressureRefuseBeforeTheEstimate() {
    expect(self.decide(exists: false, estimateGiB: nil).blockingLimit) == .checkpointPath
    let elevated = InferenceProcess.normalPressure + 1
    expect(self.decide(pressure: elevated).blockingLimit) == .memoryPressure
  }

  func testSkipRecordWritesEstimateAvailableReserveAndLimit() throws {
    struct Record: Decodable {
      let estimateBytes: Int64
      let availableBytes: Int64
      let reserveBytes: Int64
      let blockingLimit: String
    }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let data = try JSONEncoder().encode(decide(estimateGiB: 11))
    let record = try decoder.decode(Record.self, from: data)
    expect(record.estimateBytes) == 11 * gib
    expect(record.availableBytes) == 30 * gib
    expect(record.reserveBytes) == 20 * gib
    expect(record.blockingLimit) == "reserve"
  }
}
