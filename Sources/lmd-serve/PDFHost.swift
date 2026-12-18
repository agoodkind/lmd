//
//  PDFHost.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Darwin
import Foundation
import LMDServeSupport

private let log = AppLogger.logger(category: "PDFHost")

actor PDFHost {
  static let shared = PDFHost()

  private var busy = false
  private var waiting: [CheckedContinuation<Void, Never>] = []
  private var waitingBytes = 0

  func render(_ input: InlinePDF.Input) async throws -> [[InlinePDF.Page]] {
    try Task.checkCancellation()
    if busy {
      let size = input.documents.reduce(0) { $0 + $1.count }
      guard size <= InlinePDF.maximumBytes - waitingBytes else {
        throw MediaRecognition.Failure.unavailable("The PDF renderer is busy. Retry later.")
      }
      waitingBytes += size
      await withCheckedContinuation { waiting.append($0) }
      waitingBytes -= size
    }
    busy = true
    defer {
      if waiting.isEmpty {
        busy = false
      } else {
        waiting.removeFirst().resume()
      }
    }

    try Task.checkCancellation()
    do {
      let data = try await mediaReplyData(.documents(input))
      let reply = try PropertyListDecoder().decode(MediaRecognition.Reply.self, from: data)
      switch reply {
      case .pages(let pages):
        log.info("pdf.rendered documents=\(pages.count, privacy: .public)")
        return pages
      case .rejected(let failure):
        throw failure
      case .diarized, .text, .wave:
        throw MediaRecognition.Failure.unavailable("The media host did not return PDF pages.")
      }
    } catch let failure as MediaRecognition.Failure {
      throw failure
    } catch {
      try Task.checkCancellation()
      log.error("pdf.render_failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
      throw MediaRecognition.Failure.unavailable("The PDF renderer could not complete the request.")
    }
  }
}

// MARK: - PDF errors

func pdfError(_ error: MediaRecognition.Failure) -> BackendChatResult {
  let badRequest = 400
  let tooLarge = 413
  let unavailable = 503
  switch error {
  case .invalid(let message):
    return backendErrorResult(
      statusCode: badRequest, message: message, type: "invalid_request_error")
  case .tooLarge:
    let message =
      "Limit PDFs and rendered content to 64 MiB and include at most 64 images and pages."
    return backendErrorResult(
      statusCode: tooLarge, message: message, type: "invalid_request_error")
  case .unavailable(let message):
    return backendErrorResult(
      statusCode: unavailable, message: message, type: "pdf_unavailable")
  }
}

// MARK: - Renderer deadline

func schedulePDFTimeout(for process: Process) -> DispatchWorkItem {
  let limitSeconds = 30
  let limit: DispatchTimeInterval = .seconds(limitSeconds)
  let deadline = DispatchWorkItem {
    guard process.isRunning else { return }
    log.error("pdf.render_timed_out pid=\(process.processIdentifier, privacy: .public)")
    kill(process.processIdentifier, SIGKILL)
  }
  DispatchQueue.global().asyncAfter(deadline: .now() + limit, execute: deadline)
  return deadline
}
