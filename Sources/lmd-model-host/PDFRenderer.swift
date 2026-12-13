//
//  PDFRenderer.swift
//  lmd-model-host
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CoreGraphics
import Foundation
import ImageIO
import LMDServeSupport
import PDFKit

private let log = AppLogger.logger(category: "PDFRenderer")
private let signposter = AppLogger.signposter(category: "Performance")

func renderPDFs(_ input: InlinePDF.Input) throws -> [[InlinePDF.Page]] {
  try PDFRenderer.render(input, byteLimit: InlinePDF.maximumBytes)
}

// MARK: - PDFRenderer

enum PDFRenderer {
  private typealias Failure = MediaRecognition.Failure

  private static let bitsPerComponent = 8
  private static let maximumSide: CGFloat = 4_096
  private static let quarterTurn: Int32 = 90
  private static let halfTurn: Int32 = 180
  private static let invalidPage = Failure.invalid("Provide a PDF with readable page bounds.")

  static func render(_ input: InlinePDF.Input, byteLimit: Int) throws -> [[InlinePDF.Page]] {
    let interval = signposter.beginInterval("pdf.render", id: signposter.makeSignpostID())
    defer { signposter.endInterval("pdf.render", interval) }
    try Task.checkCancellation()
    guard !input.documents.isEmpty, input.imageCount >= 0 else {
      throw Failure.invalid("Provide at least one PDF and a valid image count.")
    }
    guard input.imageCount <= InlinePDF.maximumImages else { throw Failure.tooLarge }
    var remainingPages = InlinePDF.maximumImages - input.imageCount
    guard input.documents.count <= remainingPages else { throw Failure.tooLarge }
    var remainingBytes = min(byteLimit, InlinePDF.maximumBytes)
    for data in input.documents {
      guard data.count <= remainingBytes else { throw Failure.tooLarge }
      remainingBytes -= data.count
    }
    var results: [[InlinePDF.Page]] = []
    for data in input.documents {
      try Task.checkCancellation()
      let pages = try autoreleasepool {
        try renderDocument(data, pages: &remainingPages, bytes: &remainingBytes)
      }
      results.append(pages)
    }
    log.info("pdf.rendered documents=\(results.count, privacy: .public)")
    return results
  }

  private static func renderDocument(_ data: Data, pages: inout Int, bytes: inout Int) throws
    -> [InlinePDF.Page]
  {
    guard let document = PDFDocument(data: data) else {
      throw Failure.invalid("Provide a valid PDF document.")
    }
    guard !document.isEncrypted, !document.isLocked else {
      throw Failure.invalid("Remove encryption from the PDF before uploading it.")
    }
    guard document.pageCount > 0 else { throw Failure.invalid("The PDF must contain a page.") }
    guard document.pageCount <= pages else { throw Failure.tooLarge }
    pages -= document.pageCount
    var rendered: [InlinePDF.Page] = []
    for index in 0..<document.pageCount {
      try Task.checkCancellation()
      let page = try autoreleasepool {
        guard let page = document.page(at: index), let source = page.pageRef else {
          throw invalidPage
        }
        let text = page.string ?? ""
        guard text.utf8.count <= bytes else { throw Failure.tooLarge }
        bytes -= text.utf8.count
        try Task.checkCancellation()
        let png = try renderPage(source)
        guard png.count <= bytes else { throw Failure.tooLarge }
        bytes -= png.count
        return InlinePDF.Page(text: text, png: png)
      }
      rendered.append(page)
    }
    return rendered
  }

  private static func dimensions(_ bounds: CGRect, rotation: Int32) throws -> (Int, Int) {
    guard bounds.width.isFinite, bounds.height.isFinite, bounds.width > 0, bounds.height > 0,
      bounds.minX.isFinite, bounds.minY.isFinite, bounds.maxX.isFinite, bounds.maxY.isFinite,
      rotation.isMultiple(of: quarterTurn)
    else { throw invalidPage }
    let sideways = !rotation.isMultiple(of: halfTurn)
    let width = sideways ? bounds.height : bounds.width
    let height = sideways ? bounds.width : bounds.height
    let ratio = min(width, height) / max(width, height)
    guard ratio.isFinite, ratio > 0 else { throw invalidPage }
    let longest = min(maximumSide, (CGFloat(InlinePDF.maximumPixels) / ratio).squareRoot())
    let longSide = Int(longest.rounded(.down))
    let shortSide = max(1, Int((longest * ratio).rounded(.down)))
    guard longSide > 0, longSide <= InlinePDF.maximumPixels / shortSide else {
      throw Failure.tooLarge
    }
    return width >= height ? (longSide, shortSide) : (shortSide, longSide)
  }

  private static func renderPage(_ page: CGPDFPage) throws -> Data {
    let crop = page.getBoxRect(.cropBox).intersection(page.getBoxRect(.mediaBox))
    let (width, height) = try dimensions(crop, rotation: page.rotationAngle)
    let target = CGRect(x: 0, y: 0, width: width, height: height)
    let transform = page.getDrawingTransform(
      .cropBox, rect: target, rotate: 0, preserveAspectRatio: true)
    let components = [
      transform.a, transform.b, transform.c, transform.d, transform.tx, transform.ty,
    ]
    guard components.allSatisfy(\.isFinite) else { throw invalidPage }
    guard
      let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: bitsPerComponent,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      )
    else { throw Failure.tooLarge }
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(target)
    context.concatenate(transform)
    context.clip(to: crop)
    context.drawPDFPage(page)
    try Task.checkCancellation()
    let data = NSMutableData()
    guard let image = context.makeImage(),
      let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)
    else { throw invalidPage }
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw invalidPage }
    try Task.checkCancellation()
    return data as Data
  }
}
