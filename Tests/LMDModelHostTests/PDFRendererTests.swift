//
//  PDFRendererTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import CoreGraphics
import CoreText
import Foundation
import ImageIO
import LMDServeSupport
import Nimble
import PDFKit
import XCTest

@testable import lmd_model_host

final class PDFRendererTests: XCTestCase {
  private func document(_ labels: [String], encrypted: Bool = false) throws -> Data {
    let data = NSMutableData()
    let consumer = try XCTUnwrap(CGDataConsumer(data: data))
    var media = CGRect(x: 0, y: 0, width: 300, height: 300)
    var options: [CFString: CFString] = [:]
    if encrypted {
      options[kCGPDFContextUserPassword] = UUID().uuidString as CFString
      options[kCGPDFContextOwnerPassword] = UUID().uuidString as CFString
    }
    let context = try XCTUnwrap(
      CGContext(consumer: consumer, mediaBox: &media, options as CFDictionary))
    let font = CTFontCreateWithName("Helvetica" as CFString, 14, nil)
    for label in labels {
      context.beginPDFPage(nil)
      context.setFillColor(CGColor(gray: 0, alpha: 1))
      context.fill(CGRect(x: 130, y: 130, width: 40, height: 40))
      if !label.isEmpty {
        let text = NSAttributedString(
          string: label,
          attributes: [.init(kCTFontAttributeName as String): font])
        context.textPosition = CGPoint(x: 65, y: 175)
        CTLineDraw(CTLineCreateWithAttributedString(text), context)
      }
      context.endPDFPage()
    }
    context.closePDF()
    return data as Data
  }

  func testKeepsPageOrderAndSelectableTextAcrossDocuments() throws {
    let first = try document(["Page one", "Page two"])
    let second = try document([""])
    let input = InlinePDF.Input(documents: [first, second], imageCount: 1)
    let result = try renderPDFs(input)
    expect(result.map(\.count)) == [2, 1]
    let pages = try XCTUnwrap(result.first)
    expect(pages.first?.text).to(contain("Page one"))
    expect(pages.last?.text).to(contain("Page two"))
    expect(result.last?.first?.text).to(beEmpty())
    let image = try png(try XCTUnwrap(result.last?.first))
    expect(image.width * image.height) <= InlinePDF.maximumPixels
    try checkBackgroundAndMark(image)
  }

  func testRotatesTheCropBoxAndPreservesItsAspectRatio() throws {
    let pdf = try XCTUnwrap(PDFDocument(data: document(["Cropped"])))
    let page = try XCTUnwrap(pdf.page(at: 0))
    page.setBounds(CGRect(x: 50, y: 100, width: 200, height: 100), for: .cropBox)
    page.rotation = 90
    let data = try XCTUnwrap(pdf.dataRepresentation())
    let output = try renderPDFs(InlinePDF.Input(documents: [data], imageCount: 0))
    let rendered = try XCTUnwrap(output.first?.first)
    expect(rendered.text).to(contain("Cropped"))
    let image = try png(rendered)
    expect(abs(image.height - 2 * image.width)) <= 1
    expect(image.width * image.height) <= InlinePDF.maximumPixels
    try checkBackgroundAndMark(image)
  }

  func testCombinesExistingImagesAndPagesAcrossDocuments() throws {
    let data = try document(["One"])
    let input = InlinePDF.Input(documents: [data, data], imageCount: InlinePDF.maximumImages - 1)
    expect(try renderPDFs(input)).to(throwError(MediaRecognition.Failure.tooLarge))
  }

  func testCountsSourceTextAndPNGBytesAcrossDocuments() throws {
    let data = try document(["Café"])
    let single = InlinePDF.Input(documents: [data], imageCount: 0)
    let page = try XCTUnwrap(renderPDFs(single).first?.first)
    expect(page.text).to(contain("Café"))
    let total = 2 * (data.count + page.text.utf8.count + page.png.count)
    let input = InlinePDF.Input(documents: [data, data], imageCount: 0)
    let complete = try PDFRenderer.render(input, byteLimit: total)
    expect(complete.count) == 2
    expect(try PDFRenderer.render(input, byteLimit: total - 1))
      .to(throwError(MediaRecognition.Failure.tooLarge))
  }

  func testRejectsInvalidEmptyAndEncryptedPDFs() throws {
    let encrypted = try document(["Locked"], encrypted: true)
    let locked = try XCTUnwrap(PDFDocument(data: encrypted))
    expect(locked.isEncrypted) == true
    let empty = Data()
    for documents in [[], [Data("not a PDF".utf8)], [empty], [encrypted]] {
      let input = InlinePDF.Input(documents: documents, imageCount: 0)
      expect(try renderPDFs(input)).to(
        throwError { (error: MediaRecognition.Failure) in
          guard case .invalid(let reason) = error else {
            fail("Expected an invalid document error.")
            return
          }
          expect(reason.isEmpty) == false
        })
    }
  }

  private func png(_ page: InlinePDF.Page) throws -> CGImage {
    let source = try XCTUnwrap(CGImageSourceCreateWithData(page.png as CFData, nil))
    expect(CGImageSourceGetType(source) as String?) == "public.png"
    return try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
  }

  private func checkBackgroundAndMark(_ image: CGImage) throws {
    let width = image.width
    let height = image.height
    var pixels = [UInt8](repeating: 0, count: width * height)
    try pixels.withUnsafeMutableBytes { buffer in
      let context = try XCTUnwrap(
        CGContext(
          data: buffer.baseAddress,
          width: width,
          height: height,
          bitsPerComponent: 8,
          bytesPerRow: width,
          space: CGColorSpaceCreateDeviceGray(),
          bitmapInfo: CGImageAlphaInfo.none.rawValue
        ))
      context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
      context.flush()
    }
    expect(pixels[0]) == 255
    expect(pixels[(height / 2) * width + width / 2]) == 0
  }
}
