//
//  OpenAIEmbeddingRequest.swift
//  SwiftLMHostProtocol
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-16.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct OpenAIEmbeddingRequest: Decodable, Sendable {
  public enum Format: String, Decodable, Sendable {
    case base64
    case float
  }

  public struct Item: Equatable, Sendable {
    public let text: String?
    public let image: Data?
    public let audio: Data?
    public let audioFormat: String?
    public var hasMedia: Bool { image != nil || audio != nil }

    init(
      text: String?, image: String? = nil, audio: String? = nil, format: String? = nil
    ) throws {
      guard text != nil || image != nil || audio != nil else { throw Failure.invalidItem }
      self.text = text
      self.image = try image.map { try Self.inline($0, kind: "image").bytes }
      if let audio {
        let decoded = try Self.inline(audio, kind: "audio", format: format)
        self.audio = decoded.bytes
        audioFormat = decoded.format
      } else {
        self.audio = nil
        audioFormat = nil
      }
    }

    private static func inline(_ value: String, kind: String, format: String? = nil) throws
      -> (bytes: Data, format: String)
    {
      let prefix = "data:\(kind)/"
      let suffix = ";base64"
      let payload: String
      let type: String
      if let comma = value.firstIndex(of: ",") {
        let header = value[..<comma].lowercased()
        guard header.hasPrefix(prefix), header.hasSuffix(suffix) else {
          throw Failure.invalidMedia
        }
        type = String(header.dropFirst(prefix.count).dropLast(suffix.count))
        payload = String(value[value.index(after: comma)...])
      } else {
        guard kind == "audio" else { throw Failure.invalidMedia }
        type = format?.lowercased() ?? "wav"
        payload = value
      }
      guard !type.isEmpty, let bytes = Data(base64Encoded: payload), !bytes.isEmpty else {
        throw Failure.invalidMedia
      }
      if kind == "image" { return (bytes, type) }
      switch type {
      case "x-wav", "wave", "wav": return (bytes, "wav")
      case "mpeg", "mp3": return (bytes, "mp3")
      case "mp4", "x-m4a", "m4a": return (bytes, "m4a")
      case "flac", "aac", "aiff", "caf": return (bytes, type)
      default: throw Failure.invalidMedia
      }
    }
  }

  public enum Failure: Error, Sendable, CustomStringConvertible {
    case invalidItem
    case invalidMedia
    case invalidOptions
    case invalidSource

    public var description: String {
      switch self {
      case .invalidItem: "Provide text, one image or one audio clip per embedding item."
      case .invalidMedia: "Provide inline base64 image data or a supported audio recording."
      case .invalidOptions: "Use positive dimensions and disable streaming for embeddings."
      case .invalidSource: "Supply either input or a nonempty items array."
      }
    }
  }

  public static let maximumBodyBytes = 33_554_432
  public let model: String?
  public let items: [Item]
  public let dimensions: Int?
  public let format: Format

  private enum CodingKeys: String, CodingKey {
    case dimensions
    case format = "encoding_format"
    case input
    case items
    case model
    case stream
  }

  public init(from decoder: Decoder) throws {
    let fields = try decoder.container(keyedBy: CodingKeys.self)
    model = try fields.decodeIfPresent(String.self, forKey: .model)
    dimensions = try fields.decodeIfPresent(Int.self, forKey: .dimensions)
    format = try fields.decodeIfPresent(Format.self, forKey: .format) ?? .float
    guard (dimensions ?? 1) > 0, try fields.decodeIfPresent(Bool.self, forKey: .stream) != true
    else { throw Failure.invalidOptions }
    guard fields.contains(.items) != fields.contains(.input) else { throw Failure.invalidSource }
    if fields.contains(.items) {
      let records = try fields.decode([[String: String?]].self, forKey: .items)
      items = try records.map { record in
        guard record.keys.allSatisfy({ ["text", "image", "audio"].contains($0) }) else {
          throw Failure.invalidItem
        }
        return try Item(
          text: record["text", default: nil],
          image: record["image", default: nil],
          audio: record["audio", default: nil])
      }
    } else {
      items = try fields.decode(Input.self, forKey: .input).items
    }
    guard !items.isEmpty else { throw Failure.invalidSource }
  }
}

// MARK: - Content parts

extension OpenAIEmbeddingRequest {
  private struct Input: Decodable {
    let items: [Item]

    init(from decoder: Decoder) throws {
      let value = try decoder.singleValueContainer()
      do {
        items = [try Item(text: value.decode(String.self))]
      } catch let error as DecodingError {
        guard case .typeMismatch = error else { throw error }
        items = try Self.array(value)
      }
    }

    private static func array(_ value: any SingleValueDecodingContainer) throws -> [Item] {
      do {
        return try value.decode([String].self).map { try Item(text: $0) }
      } catch DecodingError.typeMismatch {
        let parts = try value.decode([Part].self)
        var text = [String]()
        var image: String?
        var audio: String?
        var format: String?
        for part in parts {
          switch part {
          case .text(let string):
            if !string.isEmpty { text.append(string) }
          case .image(let url):
            guard image == nil else { throw Failure.invalidItem }
            image = url
          case let .audio(data, hint):
            guard audio == nil else { throw Failure.invalidItem }
            audio = data
            format = hint
          }
        }
        return [
          try Item(
            text: text.isEmpty ? nil : text.joined(separator: "\n"),
            image: image,
            audio: audio,
            format: format)
        ]
      }
    }
  }

  private enum Part: Decodable {
    case audio(String, String?)
    case image(String)
    case text(String)

    private enum Key: String, CodingKey {
      case audio = "input_audio"
      case image
      case imageURL = "image_url"
      case inputImage = "input_image"
      case text
      case type
    }

    init(from decoder: Decoder) throws {
      let fields = try decoder.container(keyedBy: Key.self)
      switch try fields.decode(String.self, forKey: .type) {
      case "text":
        self = .text(try fields.decode(String.self, forKey: .text))
      case "input_audio":
        do {
          self = .audio(try fields.decode(String.self, forKey: .audio), nil)
        } catch DecodingError.typeMismatch {
          let record = try fields.decode([String: String].self, forKey: .audio)
          guard let data = record["data"] else { throw Failure.invalidMedia }
          self = .audio(data, record["format"])
        }
      case "image_url", "image", "input_image":
        let key: Key
        if fields.contains(.imageURL) {
          key = .imageURL
        } else {
          key = fields.contains(.image) ? .image : .inputImage
        }
        do {
          self = .image(try fields.decode(String.self, forKey: key))
        } catch DecodingError.typeMismatch {
          let record = try fields.decode([String: String].self, forKey: key)
          guard let url = record["url"] else { throw Failure.invalidMedia }
          self = .image(url)
        }
      default:
        throw Failure.invalidItem
      }
    }
  }
}
