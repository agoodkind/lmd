//
//  NativeSensorTests.swift
//  SwiftLMMonitorTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-15.
//  Copyright © 2026, all rights reserved.
//

import Darwin
import Nimble
import XCTest

@testable import SwiftLMMonitor

final class NativeSensorTests: XCTestCase {
  func testAvailableMemoryCountsFreeAndInactivePagesOnce() {
    var stats = vm_statistics64_data_t()
    stats.free_count = 1_300
    stats.speculative_count = 66
    stats.inactive_count = 9_012
    stats.purgeable_count = 125
    let pageSize: Int64 = 16_384
    expect(AvailableMemory.availableBytes(stats, pageSizeBytes: pageSize)) == 10_312 * pageSize
  }

  func testVMStatReportsFreePagesSeparatelyFromSpeculationAndCountsStoredPages() {
    var stats = vm_statistics64_data_t()
    stats.free_count = 1_300
    stats.speculative_count = 66
    stats.active_count = 5_678
    stats.inactive_count = 9_012
    stats.wire_count = 345
    stats.total_uncompressed_pages_in_compressor = 67_890
    stats.compressor_page_count = 10_123
    stats.pageins = 5_000_000_001
    stats.pageouts = 22
    stats.compressions = 333_333
    stats.decompressions = 444_444
    let sample = VMStat.snapshot(stats)
    expect(sample.pagesFree) == 1_234
    expect(sample.pagesActive) == 5_678
    expect(sample.pagesInactive) == 9_012
    expect(sample.pagesWired) == 345
    expect(sample.pagesCompressed) == 67_890
    expect(sample.pageins) == 5_000_000_001
    expect(sample.pageouts) == 22
    expect(sample.compressions) == 333_333
    expect(sample.decompressions) == 444_444
  }

  func testSwapUsesBinaryMegabytesAndTwoDecimalPlaces() {
    var usage = xsw_usage()
    usage.xsu_total = 4_294_967_296
    usage.xsu_used = 13_647_872
    let sample = SwapUsage.snapshot(usage)
    expect(sample.total) == "4096.00M"
    expect(sample.used) == "13.02M"
  }

  func testLoadRoundsHalfwayValuesToEvenHundredths() {
    expect(LoadAverage.roundedLoad(2.125)) == 2.12
    expect(LoadAverage.roundedLoad(2.375)) == 2.38
  }
}
