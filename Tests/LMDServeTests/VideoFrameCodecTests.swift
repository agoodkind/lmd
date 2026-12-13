import Foundation
import MLXLMCommon
import Nimble
import SwiftLMCore
import SwiftLMHostProtocol
import XCTest

@testable import LMDServeSupport
@testable import SwiftLMBackend

/// Round-trips a video `BackendChatResult` through the codec to prove the broker
/// reconstructs the same HTTP envelope and body bytes the host serialized, and
/// that typed failures survive the `failed`-frame envelope.
final class VideoFrameCodecTests: XCTestCase {
  private let requestID = UUID()

  func testBufferedResultRoundTripsBytesAndEnvelope() async throws {
    let body = Data(#"{"object":"chat.completion","choices":[]}"#.utf8)
    let frames = try await VideoFrameCodec.encode(
      result: .buffered(statusCode: 200, contentType: "application/json", body: body),
      requestID: requestID
    )
    let result = try await VideoFrameCodec.decode(frames: stream(frames))

    guard case .buffered(let statusCode, let contentType, let decodedBody) = result else {
      fail("expected buffered result")
      return
    }
    expect(statusCode) == 200
    expect(contentType) == "application/json"
    expect(decodedBody) == body
  }

  func testStreamingResultRoundTripsExactSSEBytesIncludingDone() async throws {
    let id = "chatcmpl-test"
    let created = 1
    let model = "video-model"
    let events = AsyncThrowingStream<BackendStreamEvent, Error> { continuation in
      continuation.yield(.role(id: id, created: created, model: model, role: "assistant"))
      continuation.yield(.content(id: id, created: created, model: model, content: "hi"))
      continuation.yield(
        .finish(id: id, created: created, model: model, finishReason: "stop", usage: nil))
      continuation.finish()
    }
    let frames = try await VideoFrameCodec.encode(
      result: .streaming(
        statusCode: 200,
        contentType: "text/event-stream",
        events: events,
        appendDoneFrame: true,
        lifetimeToken: nil
      ),
      requestID: requestID
    )

    // The reference bytes are exactly the body chunks the codec captured (every
    // chunk after the header), so the round-trip proves the broker replays the
    // host's serialized SSE verbatim, with the terminal [DONE] line present.
    var expected = Data()
    for frame in frames.dropFirst() {
      if case .chunk(_, let bytes) = frame {
        expected.append(bytes)
      }
    }
    expect(String(data: expected, encoding: .utf8)?.contains("data: [DONE]\n\n") ?? false) == true

    let result = try await VideoFrameCodec.decode(frames: stream(frames))
    guard case .streaming(let statusCode, let contentType, let rebuilt, let appendDone, _) = result
    else {
      fail("expected streaming result")
      return
    }
    expect(statusCode) == 200
    expect(contentType) == "text/event-stream"
    // The host already serialized [DONE]; the broker must not re-append one.
    expect(appendDone) == false

    var assembled = Data()
    for try await event in rebuilt {
      guard case .rawBytes(let bytes) = event else {
        fail("expected rawBytes events")
        return
      }
      assembled.append(bytes)
    }
    expect(assembled) == expected
  }

  func testCancellationAfterVideoHeaderDoesNotSendDone() async {
    let id = requestID
    let frames = AsyncStream<BackendFrame>.makeStream()
    let events = AsyncThrowingStream<BackendStreamEvent, Error>.makeStream()
    let task = Task {
      defer { frames.continuation.finish() }
      try await VideoFrameCodec.stream(
        result: .streaming(
          statusCode: 200,
          contentType: "text/event-stream",
          events: events.stream,
          appendDoneFrame: true,
          lifetimeToken: nil),
        requestID: id
      ) { frame in
        frames.continuation.yield(frame)
      }
    }
    var iterator = frames.stream.makeAsyncIterator()
    let header = await iterator.next()
    expect(header) != nil
    task.cancel()
    events.continuation.finish()
    let result = await task.result
    expect { try result.get() }.to(
      throwError { error in expect(error is CancellationError) == true })
    let next = await iterator.next()
    expect(next) == nil
  }

  func testProgressSurvivesVideoFramesBetweenRoleAndText() async throws {
    let request = VideoChatRouteRequest(
      model: ModelDescriptor(id: "tiny", displayName: "tiny", path: "/tiny"),
      endpoint: .chatCompletions,
      bodyData: Data(),
      wantsStream: true,
      videos: [])
    let info = MLXVLMVideoCompletionInfo(
      promptTokenCount: 8,
      generationTokenCount: 1,
      promptTime: 0.002,
      generateTime: 0.001,
      firstEmissionCount: 1,
      finishReason: "stop",
      stopSequence: "\nEND")
    for includeUsage in [true, false] {
      let events = AsyncThrowingStream<MLXVLMVideoGenerationEvent, Error> { sink in
        sink.yield(.progress(total: 8, processed: 3, timeMs: 0.5))
        sink.yield(.progress(total: 8, processed: 8, timeMs: 1.5))
        sink.yield(.chunk("yes"))
        sink.yield(.info(info))
        sink.finish()
      }
      let result = InProcessVLMVideoChatBackend.streamCompletion(
        request: request, generationEvents: events, includeUsage: includeUsage)
      let frames = try await VideoFrameCodec.encode(result: result, requestID: requestID)
      let decoded = try await VideoFrameCodec.decode(frames: stream(frames))
      guard case .streaming(_, _, let rebuilt, false, _) = decoded else {
        fail("Expected a video stream with a single terminator.")
        return
      }
      var chunks: [Data] = []
      for try await event in rebuilt { chunks.append(try encodeBackendStreamEvent(event)) }
      expect(chunks.last) == backendDoneFrame()
      let bodies = try chunks.dropLast().map { chunk in
        try JSONDecoder().decode([String: JSONValue].self, from: Data(chunk.dropFirst(6)))
      }
      try checkProgress(bodies, includeUsage: includeUsage)
    }
  }

  private func checkProgress(_ bodies: [[String: JSONValue]], includeUsage: Bool) throws {
    let start = try XCTUnwrap(bodies.first)
    expect(start["choices"])
      == .array([.object(["index": .int(0), "delta": .object(["role": .string("assistant")])])])
    let progress = bodies.dropFirst().prefix(2)
    for body in progress {
      expect(body["id"]) == start["id"]
      expect(body["created"]) == start["created"]
      expect(body["model"]) == .string("tiny")
      expect(body["object"]) == .string("chat.completion.chunk")
      expect(body["choices"]) == .array([.object(["index": .int(0), "delta": .object([:])])])
    }
    expect(progress.compactMap { $0["prompt_progress"] }) == [
      .object(["total": .int(8), "cache": .int(0), "processed": .int(3), "time_ms": .double(0.5)]),
      .object(["total": .int(8), "cache": .int(0), "processed": .int(8), "time_ms": .double(1.5)]),
    ]
    expect(bodies.dropFirst(3).first?["choices"])
      == .array([.object(["index": .int(0), "delta": .object(["content": .string("yes")])])])
    expect(bodies.last?["id"]) == start["id"]
    expect(bodies.last?["choices"])
      == .array([
        .object([
          "index": .int(0), "delta": .object([:]), "finish_reason": .string("stop"),
          "stop_sequence": .string("\nEND"),
        ])
      ])
    if includeUsage {
      expect(bodies.last?["usage"])
        == .object([
          "prompt_tokens": .int(8), "completion_tokens": .int(1), "total_tokens": .int(9),
        ])
    } else {
      expect(bodies.last?["usage"]) == nil
    }
    expect(bodies.last?["timings"])
      == .object([
        "prompt_n": .int(8), "cache_n": .int(0), "predicted_n": .int(1),
        "prompt_ms": .int(2), "predicted_ms": .int(1),
        "prompt_per_second": .int(4_000), "predicted_per_second": .int(0),
      ])
  }

  func testNotConfiguredFailureRoundTripsToTypedError() async {
    let frame = VideoFrameCodec.encodeFailure(
      VideoChatBackendError.notConfigured, requestID: requestID)
    await assertDecodeThrows(frame) { error in
      expect(error as? VideoChatBackendError) == .notConfigured
    }
  }

  func testModelMissingSamplingFPSFailureRoundTripsWithModelID() async {
    let frame = VideoFrameCodec.encodeFailure(
      VideoChatBackendError.modelMissingVideoSamplingFPS(modelID: "/m"), requestID: requestID)
    await assertDecodeThrows(frame) { error in
      expect(error as? VideoChatBackendError) == .modelMissingVideoSamplingFPS(modelID: "/m")
    }
  }

  func testRequestBuildFailureRoundTripsToSpecificCase() async {
    let errors: [VideoChatRequestBuildError] = [
      .noVideoContent, .invalidIgnoreEOS, .invalidStop, .invalidReturnProgress,
      .invalidSampling("Use a number for top_p."),
    ]
    for expected in errors {
      let frame = VideoFrameCodec.encodeFailure(expected, requestID: requestID)
      await assertDecodeThrows(frame) { error in
        expect(error as? VideoChatRequestBuildError) == expected
      }
    }
  }

  func testUnsupportedRoleFailureRoundTripsWithRole() async {
    let frame = VideoFrameCodec.encodeFailure(
      VideoChatRequestBuildError.unsupportedRole("tool"), requestID: requestID)
    await assertDecodeThrows(frame) { error in
      expect(error as? VideoChatRequestBuildError) == .unsupportedRole("tool")
    }
  }

  func testGenericFailureRoundTripsAsHostFailed() async {
    struct Boom: Error {}
    let frame = VideoFrameCodec.encodeFailure(Boom(), requestID: requestID)
    await assertDecodeThrows(frame) { error in
      guard
        case ModelServerVideoChatError.hostFailed(let message)? = error
          as? ModelServerVideoChatError
      else {
        return fail("expected hostFailed, got \(error)")
      }
      expect(message.contains("Boom")) == true
    }
  }

  func testDecodeThrowsWhenHeaderMissing() async {
    let frames: [BackendFrame] = [.done(requestID: requestID)]
    do {
      _ = try await VideoFrameCodec.decode(frames: stream(frames))
      fail("expected missingHeader")
    } catch let error as VideoFrameCodecError {
      expect(error) == .missingHeader
    } catch {
      fail("expected VideoFrameCodecError, got \(error)")
    }
  }

  private func assertDecodeThrows(
    _ frame: BackendFrame,
    _ assertion: (Error) -> Void
  ) async {
    do {
      _ = try await VideoFrameCodec.decode(frames: stream([frame]))
      fail("expected decode to throw")
    } catch {
      assertion(error)
    }
  }

  private func stream(_ frames: [BackendFrame]) -> AsyncThrowingStream<BackendFrame, Error> {
    AsyncThrowingStream { continuation in
      for frame in frames {
        continuation.yield(frame)
      }
      continuation.finish()
    }
  }
}
