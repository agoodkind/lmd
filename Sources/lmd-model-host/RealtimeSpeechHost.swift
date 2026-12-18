//
//  RealtimeSpeechHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-14.
//  Copyright © 2026, all rights reserved.
//

import AVFAudio
import AppLogger
import Darwin
import Foundation
import LMDServeSupport
import Speech

private let log = AppLogger.logger(category: "RealtimeSpeechHost")
private let signposter = AppLogger.signposter(category: "Performance")

private typealias Failure = MediaRecognition.Failure

func runRealtimeSpeechHost() async throws {
  let interval = signposter.beginInterval("speech.realtime", id: signposter.makeSignpostID())
  defer { signposter.endInterval("speech.realtime", interval) }
  let io = RealtimePipe(input: .standardInput, output: .standardOutput)
  do {
    guard
      let command = try await io.read(
        RealtimeSpeech.Command.self, limit: RealtimeSpeech.uploadLimit)
    else { return }
    switch command {
    case .start(let language):
      try await recognizeStream(language: language, io: io)
    case .startWhisper(let start):
      try await recognizeWhisperStream(
        checkpoint: start.checkpoint, language: start.language, io: io)
    case .upload(let recording):
      do {
        try await recognizeUpload(recording, io: io)
      } catch let failure as Failure {
        log.notice("speech.upload_rejected")
        try await io.write(RealtimeSpeech.Event.rejected(failure))
        return
      }
    case .audio, .startLocal, .stop:
      throw Failure.invalid("Start the transcription session before sending audio.")
    }
  } catch is CancellationError {
    log.notice("speech.disconnected")
    return
  } catch {
    log.error("speech.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    let detail: String
    switch error {
    case Failure.invalid(let message), Failure.unavailable(let message):
      detail = message
    default:
      detail = "Apple Speech could not finish. Check the audio format and speech assets."
    }
    try await io.write(RealtimeSpeech.Event.failure(detail))
    return
  }
  try await io.write(RealtimeSpeech.Event.done)
  log.info("speech.finished")
}

private func recognizeUpload(_ recording: AudioTranscription.Input, io: RealtimePipe) async throws {
  guard !recording.diarize else {
    throw Failure.invalid("Use a nonstreaming request for speaker identification.")
  }
  // The broker closes the command pipe even if SIGTERM arrives before dispatch registers it.
  signal(SIGTERM, SIG_IGN)
  let task = Task {
    try await withThrowingTaskGroup(of: Void.self) { group in
      defer { group.cancelAll() }
      group.addTask {
        if try await io.read(RealtimeSpeech.Command.self) != nil {
          throw Failure.invalid("Send only one recording per transcription session.")
        }
        throw CancellationError()
      }
      group.addTask {
        try Task.checkCancellation()
        _ = try await transcribeAudio(recording) { segment in
          try await io.write(RealtimeSpeech.Event.delta(segment))
        }
      }
      // Only transcription can succeed. Wait for both tasks to finish before sending done.
      _ = try await group.next()
    }
    try Task.checkCancellation()
  }
  let source = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
  source.setEventHandler { task.cancel() }
  source.resume()
  defer {
    source.cancel()
    signal(SIGTERM, SIG_DFL)
  }
  try await withTaskCancellationHandler {
    try await task.value
  } onCancel: {
    task.cancel()
  }
}

private func recognizeStream(language: String?, io: RealtimePipe) async throws {
  guard SpeechTranscriber.isAvailable else {
    throw Failure.unavailable("This device does not support Apple Speech transcription.")
  }
  let locale = language.map { Locale(identifier: $0) } ?? .current
  let transcriber = try await installedTranscriber(
    for: locale, timestamps: false, progressive: true)
  let source = try RealtimePCM.inputFormat()
  guard
    let format = await SpeechAnalyzer.bestAvailableAudioFormat(
      compatibleWith: [transcriber], considering: source)
  else { throw Failure.unavailable("Apple Speech cannot accept this audio format.") }
  let input = try RealtimeSpeechHost(
    source: source,
    target: format,
    makeInput: { AnalyzerInput(buffer: $0) },
    readCommand: { try await io.read(RealtimeSpeech.Command.self) })
  let analyzer = SpeechAnalyzer(modules: [transcriber])
  let results = transcriber.results
  try await analyzer.prepareToAnalyze(in: format)
  try await io.write(RealtimeSpeech.Event.ready)
  log.info("speech.ready")
  try await withThrowingTaskGroup(of: Void.self) { group in
    group.addTask {
      let audio = AsyncStream<AnalyzerInput> { await input.next() }
      let end = try await analyzer.analyzeSequence(audio)
      try await input.requireStop()
      if let end {
        try await analyzer.finalizeAndFinish(through: end)
      } else {
        try await analyzer.finalizeAndFinishThroughEndOfInput()
      }
    }
    group.addTask {
      for try await result in results where result.isFinal {
        try Task.checkCancellation()
        let text = String(result.text.characters)
        if !text.isEmpty { try await io.write(RealtimeSpeech.Event.delta(text)) }
      }
    }
    do {
      while try await group.next() != nil { try Task.checkCancellation() }
    } catch {
      group.cancelAll()
      await analyzer.cancelAndFinishNow()
      throw error
    }
  }
}

// MARK: - RealtimeSpeechHost

// The analyzer requests each buffer. Read another command only after it consumes the prior chunk.
actor RealtimeSpeechHost<Input: Sendable> {
  private let makeInput: @Sendable (AVAudioPCMBuffer) -> Input
  private let readCommand: @Sendable () async throws -> RealtimeSpeech.Command?
  private let pcm: RealtimePCM
  private var pending = ArraySlice<Input>()
  private var terminal: Result<Void, Error>?

  init(
    source: AVAudioFormat,
    target: AVAudioFormat,
    makeInput: @escaping @Sendable (AVAudioPCMBuffer) -> Input,
    readCommand: @escaping @Sendable () async throws -> RealtimeSpeech.Command?
  ) throws {
    self.makeInput = makeInput
    self.readCommand = readCommand
    self.pcm = try RealtimePCM(source: source, target: target)
  }

  func next() async -> Input? {
    do {
      try Task.checkCancellation()
      while pending.isEmpty, terminal == nil {
        guard let command = try await readCommand() else {
          throw CancellationError()
        }
        try Task.checkCancellation()
        switch command {
        case .audio(let data):
          pending = try buffers(data)
        case .stop:
          pending = try buffers(nil)
          terminal = .success(())
        case .start, .startLocal, .startWhisper:
          throw Failure.invalid("Start each transcription session only once.")
        case .upload:
          throw Failure.invalid("Send an upload as the only command in a separate session.")
        }
      }
      return pending.popFirst()
    } catch {
      pending = []
      terminal = .failure(error)
      return nil
    }
  }

  private func buffers(_ data: Data?) throws -> ArraySlice<Input> {
    let output = try pcm.convert(data)
    return output.map(makeInput)[...]
  }

  func requireStop() throws {
    guard let terminal, pending.isEmpty else {
      throw Failure.unavailable("Apple Speech stopped before it consumed all the audio.")
    }
    try terminal.get()
  }
}

// MARK: - RealtimePCM

struct RealtimePCM {
  private static let bytesPerFrame = MemoryLayout<Int16>.size
  private static let outputFrames: AVAudioFrameCount = 4_096
  private static let conversionFailure = Failure.unavailable("Cannot convert PCM for Apple Speech.")
  private let source: AVAudioFormat
  private let converter: AVAudioConverter?

  static func inputFormat() throws -> AVAudioFormat {
    guard
      let format = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: RealtimeSpeech.sampleRate,
        channels: 1,
        interleaved: false)
    else { throw conversionFailure }
    return format
  }

  init(source: AVAudioFormat, target: AVAudioFormat) throws {
    self.source = source
    if source == target {
      converter = nil
    } else {
      guard let resampler = AVAudioConverter(from: source, to: target) else {
        throw Self.conversionFailure
      }
      converter = resampler
    }
  }

  private func decode(_ data: Data) throws -> AVAudioPCMBuffer {
    guard !data.isEmpty, data.count <= RealtimeSpeech.maximumChunkBytes,
      data.count.isMultiple(of: Self.bytesPerFrame)
    else {
      throw Failure.invalid("Send one or more mono PCM16 samples per chunk, up to 256 KiB.")
    }
    let frames = AVAudioFrameCount(data.count / Self.bytesPerFrame)
    guard let buffer = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: frames),
      let samples = buffer.int16ChannelData?.pointee
    else { throw Self.conversionFailure }
    buffer.frameLength = frames
    data.copyBytes(to: UnsafeMutableRawBufferPointer(start: samples, count: data.count))
    return buffer
  }

  // Only a stop command ends the stream. A pause between chunks can leave samples in the converter.
  func convert(_ data: Data?) throws -> [AVAudioPCMBuffer] {
    let input = try data.map(decode)
    guard let converter else {
      if let input { return [input] }
      return []
    }
    var supplied = false
    var buffers = [AVAudioPCMBuffer]()
    while true {
      guard
        let output = AVAudioPCMBuffer(
          pcmFormat: converter.outputFormat, frameCapacity: Self.outputFrames)
      else { throw Self.conversionFailure }
      var failure: NSError?
      let status = converter.convert(to: output, error: &failure) { _, state in
        guard let input, !supplied else {
          state.pointee = data == nil ? .endOfStream : .noDataNow
          return nil
        }
        supplied = true
        state.pointee = .haveData
        return input
      }
      if output.frameLength > 0 { buffers.append(output) }
      switch status {
      case .haveData where output.frameLength > 0:
        continue
      case .inputRanDry where data != nil, .endOfStream where data == nil:
        return buffers
      default:
        throw Self.conversionFailure
      }
    }
  }
}
