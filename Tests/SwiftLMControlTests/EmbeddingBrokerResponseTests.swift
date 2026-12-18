//
//  EmbeddingBrokerResponseTests.swift
//  SwiftLMControlTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import Nimble
import XCTest

@testable import SwiftLMControl

final class EmbeddingBrokerResponseTests: XCTestCase {
  func testEmbeddingResponseRoundTripRetainsMatrices() throws {
    let expected: [[[Float]]] = [[[0, 1], [1, 0]], [[-1, 0]]]
    let reply = BrokerResponse.embeddingMatrices(expected)
    let encoded = try JSONEncoder().encode(reply)
    let restored = try JSONDecoder().decode(BrokerResponse.self, from: encoded)
    guard case .embeddingMatrices(let matrices) = restored else {
      fail("Expected the multi-vector XPC response.")
      return
    }
    expect(matrices) == expected
  }
}
