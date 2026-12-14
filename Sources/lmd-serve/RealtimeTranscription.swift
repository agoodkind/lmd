//
//  RealtimeTranscription.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import AsyncAlgorithms
import Foundation
import HTTPTypes
import HummingbirdCore
import HummingbirdWebSocket
import LMDServeSupport
import Synchronization

private let log = AppLogger.logger(category: "RealtimeTranscription")
private let signposter = AppLogger.signposter(category: "Performance")

func transcriptionServer() -> HTTPServerBuilder {
  let sessions = SpeechSessions()
  let configuration = HTTP1WebSocketUpgradeChannel.Configuration(
    ws: .init(maxFrameSize: RealtimeSpeech.maximumChunkBytes, validateUTF8: true))
  return .http1WebSocketUpgrade(configuration: configuration) { request, _, _ in
    guard request.method == .get, request.path == "/v1/audio/transcriptions/realtime",
      request.headerFields[.origin] == nil
    else { return .dontUpgrade }
    return .upgrade([:]) { inbound, outbound, _ in
      let session = RealtimeTranscription(inbound: inbound, outbound: outbound, sessions: sessions)
      try await session.serve()
    }
  }
}

// MARK: - SpeechSessions

private final class SpeechSessions: Sendable {
  private let pending = Mutex(0)
  private let active = Mutex(false)
  private static let limit = 8

  func begin() throws {
    try pending.withLock { count in
      guard count < Self.limit else {
        throw RealtimeSpeech.Invalid("Too many pending transcription sessions.")
      }
      count += 1
    }
  }

  func end() {
    pending.withLock { $0 -= 1 }
  }

  func acquire() throws {
    try active.withLock { occupied in
      guard !occupied else {
        throw RealtimeSpeech.Invalid("Apple Speech already has an active transcription session.")
      }
      occupied = true
    }
  }

  func release() {
    active.withLock { $0 = false }
  }
}

// MARK: - RealtimeTranscription

private struct RealtimeTranscription: Sendable {
  typealias Command = RealtimeSpeech.Command
  typealias Invalid = RealtimeSpeech.Invalid

  private static let handshakeSeconds = 10
  private static let readinessSeconds = 60
  let inbound: WebSocketInboundStream
  let outbound: WebSocketOutboundWriter
  let sessions: SpeechSessions

  func serve() async throws {
    let interval = signposter.beginInterval("transcription.socket")
    defer { signposter.endInterval("transcription.socket", interval) }
    do {
      try sessions.begin()
      defer { sessions.end() }
      try await exchange()
    } catch is CancellationError {
      log.notice("transcription.disconnected")
    } catch let error as Invalid {
      log.notice("transcription.rejected")
      try await send(["type": "error", "detail": error.detail])
      try await outbound.close(.policyViolation, reason: nil)
    } catch let error as RealtimeSpeech.HostFailure {
      log.error("transcription.host_failed")
      try await send(["type": "error", "detail": error.detail])
      try await outbound.close(.unexpectedServerError, reason: nil)
    } catch MediaRecognition.Failure.unavailable(let detail) {
      log.error("transcription.host_unavailable")
      try await send(["type": "error", "detail": detail])
      try await outbound.close(.unexpectedServerError, reason: nil)
    }
  }

  private func exchange() async throws {
    let commands = AsyncChannel<Command>()
    defer { commands.finish() }
    try await withThrowingTaskGroup(of: Void.self) { group in
      defer { group.cancelAll() }
      group.addTask {
        var stopped = false
        for try await message in inbound.messages(maxSize: RealtimeSpeech.maximumChunkBytes) {
          try Task.checkCancellation()
          guard !stopped else { throw Invalid("The client already stopped transcription.") }
          switch message {
          case .binary(let buffer):
            try await commands.send(RealtimeSpeech.audio(Data(buffer.readableBytesView)))
          case .text(let text):
            let control = try RealtimeSpeech.control(text)
            await commands.send(control)
            stopped = control == .stop
          }
        }
        throw CancellationError()
      }
      group.addTask {
        let first = try await handshake(commands)
        try sessions.acquire()
        defer { sessions.release() }
        let reply = try await withRealtimeHost { pipe in
          try await pipe.write(first)
          let ready = try await readiness(pipe)
          return try await forward(commands, pipe: pipe, transcript: ready)
        }
        try await send(reply)
      }
      _ = try await group.next()
    }
  }

  private func timeout(after seconds: Int) async throws {
    let timer = AsyncTimerSequence.repeating(every: .seconds(seconds), clock: ContinuousClock())
    var ticks = timer.makeAsyncIterator()
    guard await ticks.next() != nil else { throw CancellationError() }
  }

  private func handshake(_ commands: AsyncChannel<Command>) async throws -> Command {
    try await withThrowingTaskGroup(of: Command.self) { group in
      defer { group.cancelAll() }
      group.addTask {
        var iterator = commands.makeAsyncIterator()
        guard let command = await iterator.next() else { throw CancellationError() }
        guard case .start = command else { throw Invalid("Send start before audio.") }
        return command
      }
      group.addTask {
        try await timeout(after: Self.handshakeSeconds)
        throw Invalid("Send start within ten seconds.")
      }
      guard let first = try await group.next() else { throw CancellationError() }
      return first
    }
  }

  private func readiness(_ pipe: RealtimePipe) async throws -> RealtimeSpeech.Transcript {
    try await withThrowingTaskGroup(of: RealtimeSpeech.Event.self) { group in
      defer { group.cancelAll() }
      group.addTask {
        guard let event = try await pipe.read(RealtimeSpeech.Event.self) else {
          return .failure("The speech host closed during startup.")
        }
        return event
      }
      group.addTask {
        try await timeout(after: Self.readinessSeconds)
        return .failure("Apple Speech did not start within 60 seconds.")
      }
      guard let first = try await group.next() else { throw CancellationError() }
      var transcript = RealtimeSpeech.Transcript()
      try await send(transcript.receive(first))
      return transcript
    }
  }

  private func forward(
    _ commands: AsyncChannel<Command>, pipe: RealtimePipe, transcript: RealtimeSpeech.Transcript
  ) async throws -> [String: String] {
    try await withThrowingTaskGroup(of: [String: String]?.self) { group in
      group.addTask {
        for await command in commands {
          if case .start = command { throw Invalid("Start the transcription session only once.") }
          try await pipe.write(command)
          if command == .stop { return nil }
        }
        throw CancellationError()
      }
      group.addTask {
        var state = transcript
        while let event = try await pipe.read(RealtimeSpeech.Event.self) {
          let fields = try state.receive(event)
          if state.finished { return fields }
          try await send(fields)
        }
        throw MediaRecognition.Failure.unavailable("The speech host closed unexpectedly.")
      }
      for try await result in group {
        if let result { return result }
      }
      throw CancellationError()
    }
  }

  private func send(_ fields: [String: String]) async throws {
    let data = try JSONEncoder().encode(fields)
    guard let text = String(data: data, encoding: .utf8) else {
      throw Invalid("Cannot encode the transcript as UTF-8.")
    }
    try await outbound.writeTextMessage(text)
  }
}
