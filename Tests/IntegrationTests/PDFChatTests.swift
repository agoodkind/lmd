//
//  PDFChatTests.swift
//  IntegrationTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import CoreGraphics
import CoreText
import Foundation
import Nimble
import PDFKit
import XCTest

final class PDFChatTests: XCTestCase {
  func testSandboxedPDFPagesInChatMessagesAndResponses() async throws {
    guard let base = ProcessInfo.processInfo.environment["LMD_TEST_BASE_URL"], !base.isEmpty else {
      throw XCTSkip("Run make test-integration with the launchd test daemon.")
    }
    let fixture = try document()
    let pages = try XCTUnwrap(PDFDocument(data: fixture))
    expect(pages.pageCount) == 2
    let selectable = try XCTUnwrap(pages.page(at: 0))
    expect(selectable.string).to(contain("SAMPLE 482"))
    let raster = try XCTUnwrap(pages.page(at: 1))
    expect(raster.string ?? "").to(beEmpty())
    let encoded = fixture.base64EncodedString()
    let url = "data:application/pdf;base64,\(encoded)"
    let chat = #"{"type":"file","file":{"file_data":"\#(url)"}}"#
    let file = #"{"type":"input_file","file_data":"\#(url)"}"#
    let source = #"{"type":"base64","media_type":"application/pdf","data":"\#(encoded)"}"#
    let document = #"{"type":"document","source":\#(source)}"#
    for (endpoint, field, content) in [
      ("chat/completions", "messages", chat),
      ("messages", "messages", document),
      ("responses", "input", file),
    ] {
      let requestURL = try XCTUnwrap(URL(string: "\(base)/v1/\(endpoint)"))
      let message = #"{"role":"user","content":[\#(content)]}"#
      let extra = field == "input" ? #""store":false"# : #""max_tokens":100"#
      let body = #"{"model":"apple-vision-ocr","\#(field)":[\#(message)],\#(extra)}"#
      // Apple Vision can compile the recognition model on the first request.
      let recognitionTimeout: TimeInterval = 180
      var request = URLRequest(url: requestURL, timeoutInterval: recognitionTimeout)
      request.httpMethod = "POST"
      request.httpBody = Data(body.utf8)
      request.setValue("application/json", forHTTPHeaderField: "Content-Type")
      let (data, response) = try await URLSession.shared.data(for: request)
      let status = try XCTUnwrap(response as? HTTPURLResponse).statusCode
      let result = try XCTUnwrap(String(data: data, encoding: .utf8))
      expect(status) == 200
      expect(result).to(contain("SAMPLE 482"))
      expect(result).to(contain("ORANGE 975"))
    }
  }

  func testRepeatedInvalidPDFsReleaseTheRenderer() async throws {
    guard let base = ProcessInfo.processInfo.environment["LMD_TEST_BASE_URL"], !base.isEmpty else {
      throw XCTSkip("Run make test-integration with the launchd test daemon.")
    }
    let url = try XCTUnwrap(URL(string: "\(base)/v1/responses"))
    let encoded = Data("%PDF-1.4\ninvalid\n%%EOF".utf8).base64EncodedString()
    let file = #"{"type":"input_file","file_data":"data:application/pdf;base64,\#(encoded)"}"#
    let user = #"{"role":"user","content":[\#(file)]}"#
    let body = #"{"model":"apple-vision-ocr","input":[\#(user)],"store":false}"#
    var request = URLRequest(url: url)
    request.httpMethod = "POST"
    request.httpBody = Data(body.utf8)
    request.setValue("application/json", forHTTPHeaderField: "Content-Type")
    for _ in 0..<3 {
      let (data, response) = try await URLSession.shared.data(for: request)
      let status = try XCTUnwrap(response as? HTTPURLResponse).statusCode
      expect(status) == 400
      let message = try XCTUnwrap(String(data: data, encoding: .utf8))
      expect(message).to(contain("invalid_request_error"))
      expect(message).to(contain("PDF"))
    }
  }

  private func document() throws -> Data {
    let data = NSMutableData()
    let consumer = try XCTUnwrap(CGDataConsumer(data: data))
    var page = CGRect(x: 0, y: 0, width: 640, height: 200)
    let context = try XCTUnwrap(CGContext(consumer: consumer, mediaBox: &page, nil))
    let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 60, nil)

    func draw(_ label: String, on canvas: CGContext) {
      let text = NSAttributedString(
        string: label,
        attributes: [.init(kCTFontAttributeName as String): font])
      canvas.textPosition = CGPoint(x: 44, y: 72)
      CTLineDraw(CTLineCreateWithAttributedString(text), canvas)
    }

    context.beginPDFPage(nil)
    draw("SAMPLE 482", on: context)
    context.endPDFPage()

    let scan = try XCTUnwrap(
      CGContext(
        data: nil,
        width: Int(page.width),
        height: Int(page.height),
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    scan.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    scan.fill(page)
    scan.setFillColor(red: 1, green: 0.5, blue: 0, alpha: 1)
    scan.fill(CGRect(x: 526, y: 72, width: 64, height: 64))
    scan.setFillColor(red: 0, green: 0, blue: 0, alpha: 1)
    draw("ORANGE 975", on: scan)

    context.beginPDFPage(nil)
    context.draw(try XCTUnwrap(scan.makeImage()), in: page)
    context.endPDFPage()
    context.closePDF()
    return data as Data
  }
}
