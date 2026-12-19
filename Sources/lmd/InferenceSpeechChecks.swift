//
//  InferenceSpeechChecks.swift
//  lmd
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-18.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import MLXLMCommon

private let log = AppLogger.logger(category: "InferenceSpeechChecks")

struct InferenceSpeechChecks {
  let context: InferenceContext
  private static let timeout: TimeInterval = 180
  private static let success = 200
  private static let invalid = 400
  private static let whisper = "lmd-fixtures/whisper-upload"

  static func run(context: InferenceContext) async throws {
    log.info("speech_checks.started")
    let suite = Self(context: context)
    var checks = InferenceChecks()
    try await checks.attempt("kokoro") {
      try await suite.synthesis("kokoro", model: "fixture/kokoro")
    }
    try await checks.attempt("kitten") {
      try await suite.synthesis("kitten", model: "fixture/kitten-tts")
    }
    try await checks.attempt("apple-speech-overlap") { try await suite.overlap() }
    try await checks.attempt("whisper-http") { try await suite.whisperTranscripts() }
    try await checks.attempt("granite-http") { try await suite.graniteTranscripts() }
    try await checks.attempt("whisper-realtime") { try await suite.realtime() }
    try checks.finish(at: context.evidence.appending(component: "speech-checks.json"))
  }

  private func fixture(_ path: String) throws -> JSONValue {
    let file = context.fixtures.appending(path: path)
    return try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: file))
  }

  private func post(_ path: String, label: String, data: Data, type: String, status: Int)
    async throws -> Data
  {
    _ = try InferenceProcess.checkMemory()
    let url = context.endpoint.appending(path: path)
    var request = URLRequest(url: url, timeoutInterval: Self.timeout)
    request.httpMethod = "POST"
    request.setValue(type, forHTTPHeaderField: "Content-Type")
    request.httpBody = data
    log.debug("inference.speech_request route=\(path, privacy: .public)")
    try data.write(
      to: context.evidence.appending(component: "\(label)-request"), options: .atomic)
    let contentType = path == "v1/audio/speech" ? "audio/wav" : nil
    return try await context.send(request, label: label, status: status, contentType: contentType)
  }

  private func synthesis(_ folder: String, model: String) async throws {
    let kitten = folder == "kitten"
    let expected = try fixture("\(folder)/expected.json")
    let catalog = try await context.request(
      "/v1/audio/voices?model=\(model)", label: "\(folder)-voices"
    )
    let voices = try catalog.dList("data")
    if kitten {
      let names = try ["Bella", expected.dString("canonical_voice")].sorted()
      let ids = try voices.map { try $0.dString("id") }.sorted()
      let english = try voices.allSatisfy { try $0.dString("language") == "en-US" }
      try context.require(ids == names && english, "Kitten returned an unexpected voice catalog.")
    } else {
      let voice = try expected.dField("voice")
      let language = try expected.dField("language")
      try context.require(
        voices == [.object(["id": voice, "name": voice, "language": language])],
        "Kokoro returned an unexpected voice catalog.")
    }
    var fields = try fixture("\(folder)/speech-request.json").dMap()
    fields["model"] = .string(model)
    let wav = try await post(
      "v1/audio/speech",
      label: "\(folder)-speech",
      data: JSONEncoder().encode(JSONValue.object(fields)),
      type: "application/json",
      status: Self.success)
    let frames = try SpeechWaveProbe.samples(wav, expected: expected)
    guard kitten else { return }
    try context.require(
      frames == expected.dInt("frames"), "Kitten returned an unexpected frame count.")
    for (field, value) in [("voice", "missing"), ("response_format", "mp3")] {
      var malformed = fields
      malformed[field] = .string(value)
      let reply = try await context.request(
        "/v1/audio/speech",
        label: "kitten-invalid-\(field)",
        body: .object(malformed),
        status: Self.invalid)
      try context.require(
        reply.dField("error").dString("type") == "invalid_request_error",
        "Kitten accepted invalid \(field).")
    }
  }

  private func upload(
    _ path: String, label: String, model: String, language: String? = nil, stream: Bool = false
  ) async throws -> Data {
    let boundary = UUID().uuidString
    let audio = context.fixtures.appending(path: path)
    var fields = ["model": model, "response_format": "json"]
    fields["language"] = language
    if model != "apple-speech" { fields["stream"] = String(stream) }
    var form = Data()
    for (key, value) in fields {
      form.append(
        Data(
          "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(key)\"\r\n\r\n\(value)\r\n"
            .utf8))
    }
    form.append(
      Data(
        "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"\(audio.lastPathComponent)\"\r\nContent-Type: audio/wav\r\n\r\n"
          .utf8))
    form.append(try Data(contentsOf: audio))
    form.append(Data("\r\n--\(boundary)--\r\n".utf8))
    return try await post(
      "v1/audio/transcriptions",
      label: label,
      data: form,
      type: "multipart/form-data; boundary=\(boundary)",
      status: model == "fixture/granite-ctc" && stream ? Self.invalid : Self.success)
  }

  private func whisperTranscripts() async throws {
    let audio = "whisper/upload.wav"
    let expected = try String(
      contentsOf: context.fixtures.appending(path: "whisper/expected-transcript.txt"),
      encoding: .utf8)
    let raw = try await upload(audio, label: "whisper-upload", model: Self.whisper, stream: false)
    let text = try JSONDecoder().decode(JSONValue.self, from: raw).dString("text")
    try context.require(text == expected, "Whisper returned an unexpected transcript.")
    let streamed = try await upload(
      audio, label: "whisper-stream", model: Self.whisper, stream: true)
    let prefix = "data: "
    guard let eventText = String(data: streamed, encoding: .utf8) else {
      throw InferenceFailure("Expected UTF-8 Whisper events.")
    }
    let eventLines = eventText.split(whereSeparator: \.isNewline)
    let events = try eventLines.compactMap { line -> JSONValue? in
      guard line.hasPrefix(prefix) else { return nil }
      return try JSONDecoder().decode(
        JSONValue.self, from: Data(line.dropFirst(prefix.count).utf8))
    }
    let reference: [JSONValue] = [
      .object(["type": .string("transcript.text.delta"), "delta": .string(expected)]),
      .object(["type": .string("transcript.text.done"), "text": .string(expected)]),
    ]
    try context.require(events == reference, "Whisper returned unexpected transcript events.")
  }

  private func graniteTranscripts() async throws {
    let model = "fixture/granite-ctc"
    for stream in [false, true] {
      let payload = try await upload(
        "granite/recording.wav",
        label: "granite-\(stream)",
        model: model,
        language: "en",
        stream: stream)
      let reply = try JSONDecoder().decode(JSONValue.self, from: payload)
      if stream {
        try context.require(
          reply.dField("error").dString("type") == "invalid_request_error",
          "Granite did not reject streaming.")
      } else {
        try context.require(
          reply == fixture("granite/transcription-expected.json"),
          "Granite returned an unexpected transcript.")
      }
    }
  }

  private func overlap() async throws {
    let audio = try await upload(
      "speech/overlap.wav", label: "speech-overlap", model: "apple-speech", language: "en-US")
    let transcript = try JSONDecoder().decode(JSONValue.self, from: audio).dString("text")
    let lines = try fixture("speech/overlap.reference.json").dList("lines")
    let reference = try lines.map { try $0.dString("words") }.joined(separator: " ")
    let wordPattern = try NSRegularExpression(pattern: "[[:alnum:]']+")
    func words(_ text: String) -> [String: Int] {
      let lowered = text.lowercased()
      let contents = lowered as NSString
      let matches = wordPattern.matches(
        in: lowered, range: NSRange(location: 0, length: contents.length))
      return matches.reduce(into: [:]) { counts, match in
        let word = contents.substring(with: match.range)
        counts[word, default: 0] += 1
      }
    }
    let truth = words(reference)
    let observed = words(transcript)
    try context.require(
      !truth.isEmpty && !observed.isEmpty,
      "The overlap fixture needs nonempty speech and reference words.")
    let matched = truth.reduce(0) { total, pair in
      total + min(pair.value, observed[pair.key, default: 0])
    }
    let count = truth.values.reduce(0, +)
    let actual = observed.values.reduce(0, +)
    let report = [
      "reference_words": count, "observed_words": actual, "matched_words": matched,
      "omitted_words": count - matched, "extra_words": actual - matched,
    ]
    let file = context.evidence.appending(component: "speech-overlap-words.json")
    try JSONEncoder().encode(report).write(to: file, options: .atomic)
    log.notice(
      "overlap.recognized matched=\(matched, privacy: .public) reference=\(count, privacy: .public)"
    )
  }
}

// MARK: - SpeechWaveProbe

private enum SpeechWaveProbe {
  static func samples(_ data: Data, expected: JSONValue) throws -> Int {
    let header = 12
    let chunk = 8
    let word = 4
    let minimumFormat = 16
    func code(_ offset: Int) -> String? {
      String(data: data[offset..<(offset + word)], encoding: .ascii)
    }
    func little(_ offset: Int, _ size: Int = 2) -> Int {
      data[offset..<(offset + size)].reversed().reduce(0) { ($0 << UInt8.bitWidth) + Int($1) }
    }
    guard data.count >= header, code(0) == "RIFF", code(chunk) == "WAVE",
      little(word, word) == data.count - chunk
    else {
      throw InferenceFailure("Invalid RIFF/WAVE header.")
    }
    var position = header
    var format: Int?
    var length: Int?
    while position + chunk <= data.count {
      let tag = code(position)
      let size = little(position + word, word)
      position += chunk
      guard size <= data.count - position else { throw InferenceFailure("Truncated WAV chunk.") }
      if tag == "fmt " {
        guard size >= minimumFormat else { throw InferenceFailure("Truncated WAV format.") }
        format = position
      }
      if tag == "data" { length = size }
      position += size + (size & 1)
    }
    guard let format, let length, length > 0 else {
      throw InferenceFailure("Missing WAV audio or format.")
    }
    let channels = try expected.dInt("channels")
    let bits = try expected.dInt("bits_per_sample")
    let stride = channels * bits / UInt8.bitWidth
    let channelsOffset = 2
    let depthOffset = 14
    guard little(format) == 1, little(format + channelsOffset) == channels,
      try little(format + word, word) == expected.dInt("sample_rate"),
      little(format + depthOffset) == bits, stride > 0, little(format + header) == stride,
      length.isMultiple(of: stride)
    else { throw InferenceFailure("Unexpected PCM format.") }
    return length / stride
  }
}
