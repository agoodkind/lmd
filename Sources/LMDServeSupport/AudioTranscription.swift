//
//  AudioTranscription.swift
//  LMDServeSupport
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-11.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation

private let log = AppLogger.logger(category: "AudioTranscription")

public enum AudioTranscription {
  public static let model = "apple-speech"
  private static let fileLimit = 26_214_400
  private static let formOverhead = 65_536
  public static let bodyLimit = fileLimit + formOverhead

  public struct Input: Codable, Equatable, Sendable {
    public let audio: Data
    public let fileExtension: String
    public let language: String?
    public let diarize: Bool
    public internal(set) var whisper: WhisperCheckpoint?
    public internal(set) var granite: GraniteCTCCheckpoint?

    public var localReservation: (modelID: String, bytes: Int64)? {
      if let whisper { return (whisper.modelID, whisper.reservation) }
      if let granite { return (granite.modelID, granite.reservation) }
      return nil
    }
  }

  public struct Upload: Sendable {
    public let input: Input
    public let streaming: Bool
    let format: String
  }

  public struct Reply: Sendable {
    public let contentType: String
    public let body: Data
  }

  public typealias Failure = MediaRecognition.Failure

  private struct Transcript: Encodable {
    let text: String
  }

  public static func parse(
    contentType: String?,
    body: Data,
    resolveWhisper: ((String, Input) throws -> WhisperCheckpoint)? = nil
  ) throws -> Upload {
    try parseLocal(contentType: contentType, body: body) { requested, input in
      guard let resolveWhisper else { throw Failure.invalid("Unknown transcription model.") }
      return .whisper(try resolveWhisper(requested, input))
    }
  }

  public static func parseLocal(
    contentType: String?,
    body: Data,
    resolve: (String, Input) throws -> LocalTranscriptionCheckpoint
  ) throws -> Upload {
    guard body.count <= bodyLimit else { throw Failure.tooLarge }
    let upload = try MultipartAudio(contentType: contentType, body: body)
    guard let requested = upload.fields["model"] else {
      throw Failure.invalid("Specify apple-speech or an installed transcription model.")
    }
    guard let file = upload.file, !file.isEmpty, let fileExtension = upload.fileExtension else {
      throw Failure.invalid("Attach an audio file in the file field.")
    }
    guard file.count <= fileLimit else { throw Failure.tooLarge }
    let format = upload.fields["response_format"] ?? "json"
    let diarize = format == "diarized_json"
    guard format == "json" || format == "text" || diarize else {
      throw Failure.invalid("Set response_format to json, text or diarized_json.")
    }
    if let chunking = upload.fields["chunking_strategy"], !diarize || chunking != "auto" {
      throw Failure.invalid("Only diarized_json accepts chunking_strategy=auto.")
    }
    let streaming = try parseStream(upload.fields["stream"])
    guard !streaming || !diarize else {
      throw Failure.invalid("Set stream to false for diarized_json.")
    }
    var input = Input(
      audio: file,
      fileExtension: fileExtension,
      language: upload.fields["language"],
      diarize: diarize
    )
    if requested != model {
      guard !diarize else {
        throw Failure.invalid("Use apple-speech for diarized_json.")
      }
      switch try resolve(requested, input) {
      case .whisper(let checkpoint): input.whisper = checkpoint
      case .granite(let checkpoint):
        guard !streaming else { throw Failure.invalid("Set stream to false for Granite TurboCTC.") }
        input.granite = checkpoint
      }
    }
    return Upload(input: input, streaming: streaming, format: format)
  }

  private static func parseStream(_ value: String?) throws -> Bool {
    switch value?.lowercased() {
    case nil, "false", "0":
      return false
    case "true", "1":
      return true
    default:
      throw Failure.invalid("Set stream to true, false, 1 or 0.")
    }
  }

  @preconcurrency public static func handle(
    _ upload: Upload,
    transcribe: @Sendable (Input) async throws -> MediaRecognition.Reply
  ) async throws -> Reply {
    guard !upload.streaming else {
      throw Failure.invalid("Use the streaming handler for stream=true.")
    }
    let input = upload.input
    log.debug("transcription.accepted bytes=\(input.audio.count, privacy: .public)")
    switch try await transcribe(input) {
    case .text(let text) where !input.diarize:
      if upload.format == "text" {
        return Reply(contentType: "text/plain; charset=utf-8", body: Data(text.utf8))
      }
      return Reply(
        contentType: "application/json", body: try JSONEncoder().encode(Transcript(text: text)))
    case .diarized(let transcript) where input.diarize:
      return Reply(contentType: "application/json", body: try JSONEncoder().encode(transcript))
    case .rejected(let failure):
      throw failure
    default:
      throw Failure.unavailable("The host returned an unexpected transcript format.")
    }
  }
}

// MARK: - MultipartAudio

private struct MultipartAudio {
  private typealias Failure = AudioTranscription.Failure

  private static let malformed = Failure.invalid("Provide a complete multipart/form-data upload.")
  private static let parameterCount = 2
  private static let printableASCII: ClosedRange<UInt8> = 32...126
  private static let headerLimit = 8_192
  private static let boundaryLimit = 70
  private static let fieldLimit = 128
  private static let lineBreak = Data("\r\n".utf8)
  private static let endOfHeaders = Data("\r\n\r\n".utf8)
  private static let closing = Data("--".utf8)
  private(set) var file: Data?
  private(set) var fileExtension: String?
  private(set) var fields: [String: String] = [:]

  init(contentType: String?, body: Data) throws {
    guard let contentType else { throw Self.malformed }
    let parameters = try Self.parameters(contentType, type: "multipart/form-data")
    guard let boundary = parameters["boundary"], !boundary.isEmpty,
      boundary.utf8.count <= Self.boundaryLimit,
      boundary.utf8.allSatisfy(Self.printableASCII.contains)
    else { throw Self.malformed }
    let marker = Data("--\(boundary)".utf8)
    guard body.starts(with: marker) else { throw Self.malformed }
    var remaining = body.dropFirst(marker.count)
    let separator = Self.lineBreak + marker
    while remaining.starts(with: Self.lineBreak) {
      remaining = remaining.dropFirst(Self.lineBreak.count)
      guard let headers = remaining.prefix(Self.headerLimit).range(of: Self.endOfHeaders),
        let raw = String(data: remaining[..<headers.lowerBound], encoding: .utf8)
      else { throw Self.malformed }
      let payload = remaining[headers.upperBound...]
      let next = try Self.delimiter(in: payload, separator: separator)
      try append(headers: raw, payload: payload[..<next.lowerBound])
      remaining = payload[next.upperBound...]
    }
    guard remaining == Self.closing || remaining == Self.closing + Self.lineBreak else {
      throw Self.malformed
    }
  }

  // Boundary-like bytes in the recording only end a part at a complete delimiter line.
  private static func delimiter(in payload: Data, separator: Data) throws -> Range<Data.Index> {
    var start = payload.startIndex
    while let range = payload.range(of: separator, in: start..<payload.endIndex) {
      let suffix = payload[range.upperBound...]
      if suffix.starts(with: lineBreak) || suffix == closing || suffix == closing + lineBreak {
        return range
      }
      start = range.upperBound
    }
    throw malformed
  }

  private mutating func append(headers: String, payload: Data) throws {
    let lines = headers.components(separatedBy: "\r\n")
    let dispositions = lines.filter { $0.lowercased().hasPrefix("content-disposition:") }
    guard dispositions.count == 1, let disposition = dispositions.first else {
      throw Self.malformed
    }
    let value = String(disposition.dropFirst("content-disposition:".count))
    let parameters = try Self.parameters(value, type: "form-data")
    guard let name = parameters["name"] else { throw Self.malformed }
    switch name {
    case "file":
      guard file == nil, let filename = parameters["filename"] else { throw Self.malformed }
      let suffix = (filename as NSString).pathExtension.lowercased()
      guard ["wav", "mp3", "m4a", "flac", "aac", "aiff", "aif", "caf", "mp4"].contains(suffix)
      else {
        throw Failure.invalid(
          "Provide an audio filename with a supported extension such as .wav or .m4a.")
      }
      file = Data(payload)
      fileExtension = suffix
    case "model", "language", "response_format", "chunking_strategy", "stream":
      guard fields[name] == nil, payload.count <= Self.fieldLimit,
        let text = String(data: payload, encoding: .utf8),
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
      else { throw Self.malformed }
      fields[name] = text
    default:
      throw Failure.invalid("Unsupported transcription field \(name).")
    }
  }

  private static func parameters(_ header: String, type: String) throws -> [String: String] {
    let parts = header.components(separatedBy: ";").map { $0.trimmingCharacters(in: .whitespaces) }
    guard parts.first?.lowercased() == type else { throw malformed }
    var values: [String: String] = [:]
    for part in parts.dropFirst() {
      let pieces = part.split(separator: "=", maxSplits: 1)
      guard pieces.count == parameterCount else { throw malformed }
      let key = pieces[0].trimmingCharacters(in: .whitespaces).lowercased()
      var value = pieces[1].trimmingCharacters(in: .whitespaces)
      guard values[key] == nil else { throw malformed }
      if value.hasPrefix("\"") {
        guard value.count > 1, value.hasSuffix("\"") else { throw malformed }
        value = String(value.dropFirst().dropLast())
      }
      values[key] = value
    }
    return values
  }
}
