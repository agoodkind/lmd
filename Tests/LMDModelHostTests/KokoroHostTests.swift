//
//  KokoroHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import LMDServeSupport
import Nimble
import XCTest

@testable import lmd_model_host

final class KokoroHostTests: XCTestCase {
  private func fixture() -> KokoroCheckpoint.Request {
    let directory = FileManager.default.temporaryDirectory
    return KokoroCheckpoint.Request(
      directory: directory,
      resources: directory,
      input: "A short prompt.",
      voice: "bf_test",
      language: "en-GB",
      speed: 1,
      maximumFrames: 1_200)
  }

  func testModelHostEncodesNativeSamplesAsMonoWAV() async throws {
    let request = fixture()
    let wave = try await KokoroHost.render(request) { input in
      expect(input.voice) == "bf_test"
      expect(input.language) == "en-GB"
      expect(input.maximumFrames) == 1_200
      return ([0, 0.5, -0.5], 24_000)
    }
    expect(wave.prefix(4)) == Data("RIFF".utf8)
    expect(wave[8..<12]) == Data("WAVE".utf8)
    expect(wave.count) == 50
  }

  func testModelHostPropagatesCancellationFromNativeGeneration() async throws {
    do {
      _ = try await KokoroHost.render(fixture()) { _ in throw CancellationError() }
      fail("Expected synthesis cancellation.")
    } catch {
      guard error is CancellationError else { throw error }
    }
  }
}
