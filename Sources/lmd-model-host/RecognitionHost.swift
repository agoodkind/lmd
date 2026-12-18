//
//  RecognitionHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport

private let log = AppLogger.logger(category: "RecognitionHost")
private let signposter = AppLogger.signposter(category: "Performance")

func runRecognitionHost() async throws {
  log.info("recognition.host_started")
  signal(SIGTERM, SIG_IGN)
  let task = Task {
    let interval = signposter.beginInterval("recognition.analyze", id: signposter.makeSignpostID())
    defer { signposter.endInterval("recognition.analyze", interval) }
    try await processMedia()
  }
  let source = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
  source.setEventHandler { task.cancel() }
  source.resume()
  defer { source.cancel() }
  try await task.value
}

private func processMedia() async throws {
  guard let data = try FileHandle.standardInput.readToEnd() else {
    throw MediaRecognition.Failure.invalid("The host requires a media request.")
  }
  let input = try PropertyListDecoder().decode(MediaRecognition.Request.self, from: data)
  try Task.checkCancellation()
  let reply: MediaRecognition.Reply
  do {
    switch input {
    case .documents(let documents):
      reply = .pages(try renderPDFs(documents))
    case .images(let images):
      reply = .text(try await recognizeImageText(images))
    case .kittenSynthesis(let request):
      reply = .wave(try await KittenHost.render(request))
    case .recording(let recording):
      reply = try await transcribeAudio(recording)
    case .synthesis(let request):
      reply = .wave(try await KokoroHost.render(request))
    }
  } catch let failure as MediaRecognition.Failure {
    log.error("recognition.rejected")
    reply = .rejected(failure)
  }
  let output = try PropertyListEncoder().encode(reply)
  try FileHandle.standardOutput.write(contentsOf: output)
}
