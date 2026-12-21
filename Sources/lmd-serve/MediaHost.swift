//
//  MediaHost.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport

private let log = AppLogger.logger(category: "MediaHost")
private let signposter = AppLogger.signposter(category: "Performance")

func invokeMediaHost(_ input: MediaRecognition.Request) async throws -> String {
  try MediaRecognition.decodeReply(await mediaReplyData(input))
}

func invokeSpeechHost(_ input: AudioTranscription.Input) async throws -> MediaRecognition.Reply {
  let data = try await mediaReplyData(.recording(input))
  return try PropertyListDecoder().decode(MediaRecognition.Reply.self, from: data)
}

func mediaReplyData(_ input: MediaRecognition.Request) async throws -> Data {
  let interval = signposter.beginInterval("recognition.invoke", id: signposter.makeSignpostID())
  defer { signposter.endInterval("recognition.invoke", interval) }
  try Task.checkCancellation()
  let process = Process()
  let host = resolveSiblingBinaryPath("lmd-model-host")
  if case .documents = input {
    // The sandbox compares literal paths after macOS resolves directory symlinks.
    guard let path = realpath(host, nil) else {
      throw MediaRecognition.Failure.unavailable("Install lmd-model-host beside lmd-serve.")
    }
    defer { free(path) }
    let executable = String(cString: path)
    process.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
    process.arguments = [
      "-D", "HOST=\(executable)", "-f", resolveSiblingBinaryPath("pdf.sb"), executable,
      MediaRecognition.hostArgument,
    ]
    process.environment = [:]
    process.currentDirectoryURL = URL(fileURLWithPath: "/", isDirectory: true)
  } else {
    process.executableURL = URL(fileURLWithPath: host)
    process.arguments = [MediaRecognition.hostArgument]
  }
  let request = Pipe()
  let response = Pipe()
  process.standardInput = request
  process.standardOutput = response
  let data = try PropertyListEncoder().encode(input)
  let termination = try startMediaProcess(process)
  log.info("recognition.host_spawned pid=\(process.processIdentifier, privacy: .public)")
  let deadline: DispatchWorkItem?
  switch input {
  case .documents: deadline = schedulePDFTimeout(for: process)
  case .kittenSynthesis, .synthesis: deadline = scheduleSynthesisTimeout(for: process)
  case .images, .recording: deadline = nil
  }
  defer { deadline?.cancel() }
  return try await withTaskCancellationHandler {
    let result = await exchangeMedia(
      input: request.fileHandleForWriting,
      output: response.fileHandleForReading,
      data: data
    )
    if case .failure = result, process.isRunning { process.terminate() }
    let status = await termination.value
    try Task.checkCancellation()
    guard let bytes = try result.get(), status == EXIT_SUCCESS else {
      throw MediaRecognition.Failure.unavailable("The host could not process this media.")
    }
    return bytes
  } onCancel: {
    guard process.isRunning else { return }
    if input.isSynthesis {
      // Native speech synthesis can wait inside a Metal command. This host owns one request.
      kill(process.processIdentifier, SIGKILL)
    } else {
      process.terminate()
    }
  }
}

private func scheduleSynthesisTimeout(for process: Process) -> DispatchWorkItem {
  let limitSeconds = 120
  let deadline = DispatchWorkItem {
    guard process.isRunning else { return }
    log.error("speech.host_timed_out pid=\(process.processIdentifier, privacy: .public)")
    kill(process.processIdentifier, SIGKILL)
  }
  DispatchQueue.global().asyncAfter(deadline: .now() + .seconds(limitSeconds), execute: deadline)
  return deadline
}

private func startMediaProcess(_ process: Process) throws -> Task<Int32?, Never> {
  // A short-lived renderer can exit before the pipe reader starts.
  let exit = AsyncStream<Int32>.makeStream()
  process.terminationHandler = { child in
    let status = child.terminationStatus
    log.info(
      "recognition.host_exited pid=\(child.processIdentifier, privacy: .public) status=\(status, privacy: .public)"
    )
    exit.continuation.yield(status)
    exit.continuation.finish()
  }
  try process.run()
  // Keep waiting for the child even if the HTTP task cancels its request.
  return Task {
    var statuses = exit.stream.makeAsyncIterator()
    return await statuses.next()
  }
}

private func exchangeMedia(input: FileHandle, output: FileHandle, data: Data)
  async -> Result<Data?, Error>
{
  await withCheckedContinuation { continuation in
    DispatchQueue.global().async {
      do {
        guard fcntl(input.fileDescriptor, F_SETNOSIGPIPE, 1) != -1 else {
          throw CocoaError(.fileWriteUnknown)
        }
        try input.write(contentsOf: data)
        try input.close()
        let result = try output.readToEnd()
        try output.close()
        continuation.resume(returning: .success(result))
      } catch {
        log.error(
          "recognition.exchange_failed kind=\(String(reflecting: type(of: error)), privacy: .public)"
        )
        input.closeFile()
        output.closeFile()
        continuation.resume(returning: .failure(error))
      }
    }
  }
}
