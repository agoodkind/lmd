//
//  VisionOCRRoute.swift
//  lmd-serve
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import LMDServeSupport

private let log = AppLogger.logger(category: "VisionOCRRoute")
private let badRequest = 400
private let serviceUnavailable = 503

func recognizeText(in ingress: ParsedChatIngress) async throws -> BackendChatResult {
  do {
    let images = try VisionOCR.images(from: ingress.bodyData)
    let text = try await invokeMediaHost(.images(images))
    log.notice("ocr.completed")
    return try VisionOCR.response(text, streaming: ingress.wantsStream)
  } catch MediaRecognition.Failure.invalid(let message) {
    return backendErrorResult(
      statusCode: badRequest, message: message, type: "invalid_request_error")
  } catch is CancellationError {
    throw CancellationError()
  } catch {
    log.error("ocr.failed kind=\(String(reflecting: type(of: error)), privacy: .public)")
    return backendErrorResult(
      statusCode: serviceUnavailable,
      message: "Apple Vision could not recognize the image text.",
      type: "ocr_unavailable"
    )
  }
}
