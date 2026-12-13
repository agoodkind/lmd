//
//  VisionOCRHostTests.swift
//  LMDModelHostTests
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import CoreGraphics
import CoreText
import Foundation
import ImageIO
import Nimble
import XCTest

@testable import lmd_model_host

final class VisionOCRHostTests: XCTestCase {
  func testReadsGeneratedText() async throws {
    let image = try Self.render("SAMPLE 482")
    let text = try await recognizeImageText([image])
    expect(text).to(contain("SAMPLE 482"))
  }

  private static func render(_ text: String) throws -> Data {
    let width = 720
    let height = 180
    let context = try XCTUnwrap(
      CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      ))
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 68, nil)
    let label = NSAttributedString(
      string: text,
      attributes: [.init(kCTFontAttributeName as String): font])
    context.textPosition = CGPoint(x: 50, y: 60)
    CTLineDraw(CTLineCreateWithAttributedString(label), context)
    let image = try XCTUnwrap(context.makeImage())
    let data = NSMutableData()
    let destination = try XCTUnwrap(
      CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil))
    CGImageDestinationAddImage(destination, image, nil)
    guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
    return data as Data
  }
}
