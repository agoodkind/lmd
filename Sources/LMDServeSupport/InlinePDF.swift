//
//  InlinePDF.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-12.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InlinePDF")

// MARK: - InlinePDF

public enum InlinePDF {
  public static let maximumImages = 64
  public static let maximumBytes = 67_108_864
  public static let maximumPixels = 1_048_576

  public struct Input: Codable, Sendable {
    public let documents: [Data]
    public let imageCount: Int

    public init(documents: [Data], imageCount: Int) {
      self.documents = documents
      self.imageCount = imageCount
    }
  }

  public struct Page: Codable, Sendable {
    public let text: String
    public let png: Data

    public init(text: String, png: Data) {
      self.text = text
      self.png = png
    }
  }

  private typealias Failure = MediaRecognition.Failure
  private typealias Fields = [String: JSONValue]

  @preconcurrency
  public static func expand(
    _ ingress: ParsedChatIngress,
    render: @Sendable (Input) async throws -> [[Page]]
  ) async throws -> ParsedChatIngress {
    guard
      [OpenAIChatEndpoint.chatCompletions, .countTokens, .applyTemplate].contains(ingress.endpoint),
      case .array(let messages) = ingress.json["messages"].map(JSONValue.from)
    else { return ingress }

    var request = Request()
    for message in messages { try request.collect(message) }
    guard !request.documents.isEmpty else { return ingress }
    let signposter = AppLogger.signposter()
    let interval = signposter.beginInterval("ExpandInlinePDF")
    defer { signposter.endInterval("ExpandInlinePDF", interval) }
    let pages: [[Page]]
    do {
      pages = try await render(Input(documents: request.documents, imageCount: request.imageCount))
    } catch let failure as Failure {
      throw failure
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      throw Failure.unavailable("The PDF renderer could not process the request.")
    }
    try request.validate(pages)
    var replacements = pages.makeIterator()
    var fields = ingress.json.filter { $0.key != "messages" }.mapValues(JSONValue.from)
    fields["messages"] = .array(
      try messages.map { try replacingFiles(in: $0, pages: &replacements) })
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    let data = try encoder.encode(fields)
    log.debug("pdf.expanded documents=\(pages.count, privacy: .public)")
    return try parseChatIngress(endpoint: ingress.endpoint, bodyData: data)
  }

  private struct Request: Sendable {
    var documents: [Data] = []
    var imageCount = 0
    var remaining = maximumBytes

    mutating func collect(_ value: JSONValue) throws {
      guard case .object(let message) = value else { return }
      if case .object(let part) = message["content"], isFile(part) {
        throw Failure.invalid("Send PDF files in a user message content array.")
      }
      guard case .array(let parts) = message["content"] else { return }
      for case .object(let part) in parts {
        if isFile(part) {
          guard message["role"] == .string("user") else {
            throw Failure.invalid("Only user messages can include PDF files.")
          }
          guard documents.count + imageCount < maximumImages else { throw Failure.tooLarge }
          let bytes = try document(part, remaining: remaining)
          remaining -= bytes.count
          documents.append(bytes)
        } else if part["type"] == .string("image_url") {
          imageCount += 1
          if !documents.isEmpty, documents.count + imageCount > maximumImages {
            throw Failure.tooLarge
          }
        }
      }
    }

    func validate(_ pages: [[Page]]) throws {
      guard pages.count == documents.count, pages.allSatisfy({ !$0.isEmpty }) else {
        throw Failure.unavailable("The PDF renderer must return pages for each document.")
      }
      var bytes = remaining
      var images = maximumImages - imageCount
      for document in pages {
        guard document.count <= images else { throw Failure.tooLarge }
        images -= document.count
        for page in document {
          guard !page.png.isEmpty else {
            throw Failure.unavailable("The PDF renderer returned an empty page image.")
          }
          guard page.png.count <= bytes else { throw Failure.tooLarge }
          bytes -= page.png.count
          let textBytes = page.text.utf8.count
          guard textBytes <= bytes else { throw Failure.tooLarge }
          bytes -= textBytes
        }
      }
    }
  }

  private static func isFile(_ part: Fields) -> Bool {
    if case .string(let type) = part["type"],
      ["file", "input_file", "document", "file_url"].contains(type)
    {
      return true
    }
    return ["file", "file_id", "file_data", "file_url"].contains { part[$0] != nil }
  }

  private static func document(_ part: Fields, remaining: Int) throws -> Data {
    guard part["type"] == .string("file"), Set(part.keys) == ["type", "file"],
      case .object(let file) = part["file"],
      file.keys.allSatisfy({ $0 == "file_data" || $0 == "filename" }),
      case .string(let source) = file["file_data"]
    else {
      throw Failure.invalid("Use a file object with inline PDF file_data and an optional filename.")
    }
    if let name = file["filename"] {
      guard case .string = name else { throw Failure.invalid("The PDF filename must be a string.") }
    }
    let header = "data:application/pdf;base64,"
    let payload = source.hasPrefix(header) ? source.dropFirst(header.count) : source[...]
    let groupBytes = 3
    let groupCharacters = 4
    let encodedLimit = ((remaining + groupBytes - 1) / groupBytes) * groupCharacters
    guard payload.utf8.count <= encodedLimit else { throw Failure.tooLarge }
    guard let data = Data(base64Encoded: String(payload)), data.starts(with: "%PDF-".utf8) else {
      throw Failure.invalid("Provide a base64 PDF or a data:application/pdf;base64 URL.")
    }
    guard data.count <= remaining else { throw Failure.tooLarge }
    return data
  }

  private static func replacingFiles(
    in value: JSONValue,
    pages: inout IndexingIterator<[[Page]]>
  ) throws -> JSONValue {
    guard case .object(var message) = value, case .array(let parts) = message["content"] else {
      return value
    }
    var result: [JSONValue] = []
    for item in parts {
      guard case .object(let part) = item, part["type"] == .string("file") else {
        result.append(item)
        continue
      }
      guard let document = pages.next() else {
        throw Failure.unavailable("The PDF renderer omitted a document.")
      }
      for page in document {
        if !page.text.isEmpty {
          result.append(.object(["type": .string("text"), "text": .string(page.text)]))
        }
        let url = "data:image/png;base64,\(page.png.base64EncodedString())"
        result.append(
          .object(["type": .string("image_url"), "image_url": .object(["url": .string(url)])]))
      }
    }
    message["content"] = .array(result)
    return .object(message)
  }
}
