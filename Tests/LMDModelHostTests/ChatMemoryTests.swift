//
//  ChatMemoryTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import SwiftLMHostProtocol
import XCTest

@testable import lmd_model_host

final class ChatMemoryTests: XCTestCase {
  func testReadsSwiftLMAllocatorBytesWithoutRounding() async throws {
    let stats = try await ChatMemory.sample(
      port: 4_562, processID: ProcessInfo.processInfo.processIdentifier
    ) { request in
      let url = try XCTUnwrap(request.url)
      expect(url.path) == "/swiftlmd/memory"
      expect(url.port) == 4_562
      let response = try XCTUnwrap(
        HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil))
      let payload = """
        {"activeBytes":12345,"cacheBytes":700,"peakBytes":70001,
         "loadPeakBytes":53301,"limitBytes":90000}
        """
      return (Data(payload.utf8), response)
    }
    expect(stats.rssBytes) > 0
    expect(stats.gpuActiveBytes) == 12_345
    expect(stats.gpuCacheBytes) == 700
    expect(stats.allocator?.loadPeakBytes) == 53_301
    expect(stats.allocator?.peakBytes) == 70_001
    expect(stats.allocator?.limitBytes) == 90_000
    expect(stats.reasoning) == nil
  }

  func testForwardsMeasuredReasoningAlongsideAllocatorReadings() async throws {
    let stats = try await ChatMemory.sample(
      port: 4_562, processID: ProcessInfo.processInfo.processIdentifier
    ) { request in
      let url = try XCTUnwrap(request.url)
      let response = try XCTUnwrap(
        HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil))
      let payload = """
        {"activeBytes":42,"cacheBytes":7,"peakBytes":90,"loadPeakBytes":60,"limitBytes":100,
         "reasoning":{"efforts":["low","high"],"default":"low","aliases":{"medium":"high"},
                      "forced":"high","thinks":true}}
        """
      return (Data(payload.utf8), response)
    }
    let measured = try XCTUnwrap(stats.reasoning)
    expect(measured.efforts) == ["low", "high"]
    expect(measured.defaultEffort) == "low"
    expect(measured.aliases) == ["medium": "high"]
    expect(measured.forcedEffort) == "high"
    expect(measured.thinks?.rawValue) == true
    guard case let .stats(_, _, _, allocator) = stats.frame else {
      fail("The memory sample must produce a stats frame.")
      return
    }
    expect(allocator?.peakBytes) == 90
    expect(allocator?.reasoning) == measured
  }

  func testMissingAllocatorReadingsFailInsteadOfReportingZero() async throws {
    do {
      _ = try await ChatMemory.sample(
        port: 4_562, processID: ProcessInfo.processInfo.processIdentifier
      ) { request in
        let url = try XCTUnwrap(request.url)
        let response = try XCTUnwrap(
          HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil))
        return (Data("{}".utf8), response)
      }
      fail("An incomplete allocator report cannot establish memory use.")
    } catch let error as DecodingError {
      guard case .keyNotFound = error else { throw error }
    }
  }
}
