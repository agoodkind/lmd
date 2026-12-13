import Nimble
import XCTest

@testable import SwiftLMHostProtocol

final class FramesTests: XCTestCase {
  private func roundTrip<T: Codable & Equatable>(_ value: T) throws -> T {
    let data = try JSONEncoder().encode(value)
    return try JSONDecoder().decode(T.self, from: data)
  }

  func testBackendRequestRoundTrips() throws {
    let id = UUID()
    let req = BackendRequest(
      requestID: id,
      kind: .chat,
      openAIBody: Data([1, 2, 3]),
      stream: true,
      endpointPath: "/v1/chat/completions",
      headers: ["X-LMD-Request-ID": id.uuidString]
    )
    expect(try self.roundTrip(req)) == req
  }

  func testEveryFrameCaseRoundTrips() throws {
    let id = UUID()
    let frames: [BackendFrame] = [
      .hello(spawnToken: "tok-123"),
      .ready,
      .responseStarted(requestID: id, statusCode: 200, contentType: "text/event-stream"),
      .chunk(requestID: id, data: Data("data: {}\n\n".utf8)),
      .vectors(requestID: id, dims: 2, payload: Data([0, 0, 0, 0, 0, 0, 128, 63])),
      .usage(requestID: id, promptTokens: 9, completionTokens: 2),
      .done(requestID: id),
      .failed(requestID: id, message: "boom"),
      .stats(rssBytes: 1_024, gpuActiveBytes: 2_048, gpuCacheBytes: 512),
      .metricsSnapshot(Data("{}".utf8)),
    ]
    for frame in frames {
      expect(try self.roundTrip(frame)) == frame
    }
  }

  func testMeasuredFootprintDoesNotAddUnifiedMemoryTwice() throws {
    let stats = BackendStats(
      rssBytes: 4_096,
      gpuActiveBytes: 2_048,
      gpuCacheBytes: 512,
      allocator: .init(peakBytes: 8_192, loadPeakBytes: 4_096, limitBytes: 16_384))
    expect(stats.footprintBytes) == 4_096
    let frame = try roundTrip(stats.frame)
    guard case let .stats(_, active, cache, snapshot) = frame else {
      fail("Expected the measured model memory.")
      return
    }
    expect(active) == 2_048
    expect(cache) == 512
    expect(snapshot?.peakBytes) == 8_192
    expect(snapshot?.loadPeakBytes) == 4_096
    expect(snapshot?.reasoning) == nil
  }

  func testLegacyMemoryFrameAndSnapshotDecodeWithoutReasoning() throws {
    let frame = Data(#"{"stats":{"rssBytes":100,"gpuActiveBytes":42,"gpuCacheBytes":7}}"#.utf8)
    let snapshot = Data(#"{"rss_bytes":100,"gpu_active_bytes":42,"gpu_cache_bytes":7}"#.utf8)
    let decoder = JSONDecoder()
    let stats = try decoder.decode(BackendStats.self, from: snapshot)
    expect(stats.reasoning) == nil
    expect(try decoder.decode(BackendFrame.self, from: frame)) == stats.frame
  }

  func testReasoningDistinguishesDisabledAndUnmeasuredTemplates() throws {
    struct WireValue: Decodable {
      let thinks: Bool
    }
    let disabled = BackendReasoning(
      efforts: ["low", "high"],
      defaultEffort: "off",
      aliases: ["minimal": "low"],
      thinks: .init(rawValue: false))
    let wire = try JSONEncoder().encode(disabled)
    expect(try JSONDecoder().decode(WireValue.self, from: wire).thinks) == false
    let unmeasured = Data(#"{"efforts":[],"aliases":{},"default":null,"forced":null}"#.utf8)
    let unknown = try JSONDecoder().decode(BackendReasoning.self, from: unmeasured)
    expect(unknown.thinks) == nil
    for reading in [disabled, unknown] {
      let stats = BackendStats(
        rssBytes: 100,
        gpuActiveBytes: 42,
        gpuCacheBytes: 7,
        allocator: .init(peakBytes: 70, loadPeakBytes: 60, limitBytes: 120, reasoning: reading))
      expect(try self.roundTrip(stats)) == stats
      guard case let .stats(_, _, _, result) = try roundTrip(stats.frame) else {
        fail("Expected a stats frame with template capabilities.")
        return
      }
      expect(result?.reasoning) == reading
    }
  }

  func testThrottleLevelRoundTrips() throws {
    for level in [ThrottleLevel.none, .mild, .hard] {
      expect(try self.roundTrip(level)) == level
    }
  }

  func testHostInboundRequestRoundTrips() throws {
    let req = BackendRequest(
      requestID: UUID(), kind: .embedding, openAIBody: Data([4, 5, 6]), stream: false)
    let inbound = HostInbound.request(req)
    expect(try self.roundTrip(inbound)) == inbound
  }

  func testHostInboundControlRoundTrips() throws {
    let cancel = HostInbound.control(.cancel(UUID()))
    expect(try self.roundTrip(cancel)) == cancel
    for level in [ThrottleLevel.none, .mild, .hard] {
      let inbound = HostInbound.control(.applyPowerThrottle(level))
      expect(try self.roundTrip(inbound)) == inbound
    }
  }
}
