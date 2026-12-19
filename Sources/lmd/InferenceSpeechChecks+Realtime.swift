//
//  InferenceSpeechChecks+Realtime.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Foundation

private let log = AppLogger.logger(category: "InferenceSpeechRealtime")

extension InferenceSpeechChecks {
  private struct TranscriptEvent: Decodable, Sendable {
    let type: String
    let delta: String?
    let text: String?
    let detail: String?
  }

  private func receive(_ socket: URLSessionWebSocketTask) async throws -> TranscriptEvent {
    let clock = DispatchSource.makeTimerSource()
    let ticks = AsyncStream<Void>.makeStream()
    let deadline = 120
    clock.schedule(deadline: .now() + .seconds(deadline))
    clock.setEventHandler { ticks.continuation.yield(()) }
    clock.resume()
    defer {
      clock.cancel()
      ticks.continuation.finish()
    }
    return try await withThrowingTaskGroup(of: TranscriptEvent.self) { group in
      defer { group.cancelAll() }
      group.addTask {
        guard case .string(let text) = try await socket.receive() else {
          throw InferenceFailure("Expected a JSON transcript frame.")
        }
        let event = try JSONDecoder().decode(TranscriptEvent.self, from: Data(text.utf8))
        if event.type == "error" {
          throw InferenceFailure(event.detail ?? "The realtime Whisper route returned an error.")
        }
        return event
      }
      group.addTask {
        var iterator = ticks.stream.makeAsyncIterator()
        guard await iterator.next() != nil else { throw CancellationError() }
        socket.cancel(with: .goingAway, reason: nil)
        throw InferenceFailure("The broker did not return a transcript frame within 120 seconds.")
      }
      guard let event = try await group.next() else { throw CancellationError() }
      return event
    }
  }

  private func fixturePCM(_ url: URL) throws -> Data {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatInt16, interleaved: true)
    let format = file.processingFormat
    let rate: Double = 16_000
    guard format.sampleRate == rate, format.channelCount == 1,
      file.length > 0, let frameCount = AVAudioFrameCount(exactly: file.length),
      let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount)
    else { throw InferenceFailure("Use the reduced 16 kHz mono Whisper WAV fixture.") }
    try file.read(into: buffer)
    guard buffer.frameLength > 0, let samples = buffer.int16ChannelData?.pointee else {
      throw InferenceFailure("The reduced Whisper WAV did not contain PCM16 samples.")
    }
    return Data(bytes: samples, count: Int(buffer.frameLength) * MemoryLayout<Int16>.size)
  }

  func realtime() async throws {
    _ = try InferenceProcess.checkMemory()
    var parts = URLComponents(url: context.endpoint, resolvingAgainstBaseURL: false)
    parts?.scheme = "ws"
    parts?.path = "/v1/audio/transcriptions/realtime"
    guard let endpoint = parts?.url, let host = endpoint.host(),
      ["127.0.0.1", "localhost", "::1", "[::1]"].contains(host)
    else { throw InferenceFailure("Use the isolated loopback broker for realtime speech.") }
    let fixture = context.fixtures.appending(component: "whisper")
    let audio = try fixturePCM(fixture.appendingPathComponent("upload.wav"))
    let expected = try String(
      contentsOf: fixture.appendingPathComponent("expected-transcript.txt"), encoding: .utf8
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    guard !expected.isEmpty else {
      throw InferenceFailure("The Whisper transcript fixture is empty.")
    }

    let session = URLSession(configuration: .ephemeral)
    let socket = session.webSocketTask(with: endpoint)
    defer {
      socket.cancel(with: .normalClosure, reason: nil)
      session.invalidateAndCancel()
    }
    socket.resume()
    try await socket.send(
      .string(#"{"type":"start","model":"lmd-fixtures/whisper-upload","language":"en"}"#))
    guard try await receive(socket).type == "ready" else {
      throw InferenceFailure("The broker must report ready before the client sends PCM.")
    }

    let samplesInWindow = 480_000
    let bytesInWindow = samplesInWindow * MemoryLayout<Int16>.size
    let bytesInFrame = 32_000
    var window = Data()
    window.reserveCapacity(bytesInWindow)
    while window.count < bytesInWindow {
      window.append(audio.prefix(bytesInWindow - window.count))
    }
    for offset in stride(from: 0, to: bytesInWindow, by: bytesInFrame) {
      let end = min(offset + bytesInFrame, bytesInWindow)
      try await socket.send(.data(Data(window[offset..<end])))
    }

    let beforeStop = try await receive(socket)
    guard beforeStop.type == "transcript.delta", beforeStop.delta == expected else {
      throw InferenceFailure(
        "A complete Whisper window must produce the fixture transcript before stop.")
    }
    try await socket.send(.string(#"{"type":"stop"}"#))
    let final = try await receive(socket)
    guard final.type == "transcript.done", final.text == expected else {
      throw InferenceFailure("The final Whisper transcript did not match the pre-stop delta.")
    }
    log.notice("whisper.realtime_verified")
  }
}
