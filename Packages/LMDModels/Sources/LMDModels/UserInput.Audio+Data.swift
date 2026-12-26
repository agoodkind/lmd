//
//  UserInput.Audio+Data.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-25.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX
import MLXLMCommon

private let log = MLXLogger(label: "AudioData")

extension UserInput.Audio {
  private static let dataScheme = "data"
  private static let mediaType = "audio/"

  /// Keep an encoded clip in memory until a processor requests its waveform.
  public static func data(_ data: Data, format: String) -> Self {
    let name = format.filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
    var components = URLComponents()
    components.scheme = dataScheme
    components.path = mediaType + name + ";base64," + data.base64EncodedString()
    let url = components.url
    precondition(url != nil, "Encode the audio clip as a data URL.")
    return .url(url.unsafelyUnwrapped)
  }

  /// The library's decoder reads files. Write an in-memory clip to a temporary file first.
  func waveform(processing: UserInput.AudioProcessing) async throws -> MaterializedArray {
    guard case .url(let source) = source, source.scheme == Self.dataScheme else {
      return try await asMLXArray(processing: processing)
    }
    let type = source.path(percentEncoded: false).prefix { $0 != ";" }
    let file = FileManager.default.temporaryDirectory
      .appendingPathComponent(UUID().uuidString)
      .appendingPathExtension(String(type.dropFirst(Self.mediaType.count)))
    try Data(contentsOf: source).write(to: file)
    log.debug("audio.staged bytes=\(source.absoluteString.utf8.count)")
    defer {
      do {
        try FileManager.default.removeItem(at: file)
      } catch {
        log.error("audio.cleanup_failed error=\(error.localizedDescription)")
      }
    }
    return try await Self.url(file).asMLXArray(processing: processing)
  }
}
