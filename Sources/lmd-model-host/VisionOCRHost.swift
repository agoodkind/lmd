//
//  VisionOCRHost.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import ImageIO
import LMDServeSupport
import Vision

private let log = AppLogger.logger(category: "VisionOCRHost")
private let signposter = AppLogger.signposter(category: "Performance")
private let maximumDimension = 4_096

func recognizeImageText(_ images: [Data]) async throws -> String {
  guard #available(macOS 15, *) else {
    throw MediaRecognition.Failure.unavailable(
      "Apple Vision text recognition requires macOS 15 or later.")
  }
  let interval = signposter.beginInterval("vision.ocr", id: signposter.makeSignpostID())
  defer { signposter.endInterval("vision.ocr", interval) }
  let options =
    [
      kCGImageSourceCreateThumbnailFromImageAlways: true as CFBoolean,
      kCGImageSourceCreateThumbnailWithTransform: true as CFBoolean,
      kCGImageSourceThumbnailMaxPixelSize: maximumDimension as CFNumber,
    ] as CFDictionary
  var request = RecognizeTextRequest()
  request.recognitionLevel = .accurate
  request.automaticallyDetectsLanguage = true
  var pages: [String] = []
  for data in images {
    try Task.checkCancellation()
    guard let source = CGImageSourceCreateWithData(data as CFData, nil),
      CGImageSourceGetCount(source) > 0,
      let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    else {
      throw MediaRecognition.Failure.invalid("Provide an image that macOS can decode.")
    }
    let observations = try await request.perform(on: image)
    let lines = observations.compactMap { $0.topCandidates(1).first?.string }
    pages.append(lines.joined(separator: "\n"))
  }
  log.info("ocr.recognized images=\(pages.count, privacy: .public)")
  return pages.joined(separator: "\n\n")
}
