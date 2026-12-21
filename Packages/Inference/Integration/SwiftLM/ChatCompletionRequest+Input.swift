//
//  ChatCompletionRequest+Input.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import CoreImage
import Foundation
import ImageIO
import LMDModels
import MLXLMCommon

private let log = AppLogger.logger(category: "ChatCompletionRequestInput")

extension ChatCompletionRequest {
  func validateTextOnly(for mode: String) throws {
    for message in messages {
      if case .invalid = message.content {
        throw ChatConstraint.invalid(.messages, "Provide text content for \(mode).")
      }
      if case .parts(let parts) = message.content,
        !parts.allSatisfy({ $0.type == "text" && $0.validImageOrText })
      {
        throw ChatConstraint.invalid(.messages, "\(mode) supports text input only.")
      }
    }
  }

  func flintMessages(_ chat: [Chat.Message]) -> [[String: any Sendable]] {
    // Flint's template has separate developer and reasoning fields.
    var rendered = DefaultMessageGenerator().generate(messages: chat)
    for (index, source) in messages.enumerated() {
      if source.role == "developer" { rendered[index]["role"] = "developer" }
      if source.role == "assistant", let prior = source.reasoning_content ?? source.reasoning {
        rendered[index]["reasoning_content"] = prior
        rendered[index]["content"] = source.textContent
      }
    }
    return rendered
  }

  func visionDraftMessages(decoder: String) throws -> [Chat.Message] {
    try messages.map { message in
      if case .invalid = message.content {
        throw ChatConstraint.invalid(.messages, "Provide text or content parts for \(decoder).")
      }
      guard case .parts(let parts) = message.content else { return message.toChatMessage() }
      guard parts.allSatisfy(\.validImageOrText) else {
        throw ChatConstraint.invalid(
          .messages, "Vision \(decoder) supports text and image_url parts only.")
      }
      let turn = message.toChatMessage()
      guard turn.images.count == parts.count(where: { $0.type == "image_url" }) else {
        throw ChatConstraint.invalid(.messages, "Provide a readable image for each image_url.")
      }
      try Self.validateImageURLs(turn)
      return turn
    }
  }

  private static func validateImageURLs(_ turn: Chat.Message) throws {
    for image in turn.images {
      guard case .url(let url) = image.source else { continue }
      let web = url.scheme?.lowercased() == "http" || url.scheme?.lowercased() == "https"
      guard (url.isFileURL && !url.path.isEmpty) || (web && url.host?.isEmpty == false) else {
        throw ChatConstraint.invalid(
          .messages, "Provide an image data URL, file URL or HTTP(S) URL.")
      }
    }
  }

  func qwen3OmniMessages(stillImages: Bool) throws -> [Chat.Message] {
    guard modalities == nil || modalities == ["text"], audioOutput == nil else {
      throw ChatConstraint.invalid(
        .messages, "Qwen3 Omni Thinker produces text. Request text output.")
    }
    return try messages.map { message in
      try Self.omniTurn(message, stillImages: stillImages)
    }
  }

  private static func omniTurn(_ message: Message, stillImages: Bool) throws -> Chat.Message {
    if case .invalid = message.content {
      throw ChatConstraint.invalid(
        .messages, "Provide text or content parts for Qwen3 Omni Thinker.")
    }
    guard case .parts(let parts) = message.content else { return message.toChatMessage() }
    var waveforms: [UserInput.Audio] = []
    var images = 0
    for part in parts {
      if part.validImageOrText {
        guard part.type != "image_url" || stillImages else {
          throw ChatConstraint.invalid(
            .messages, "Load Qwen3 Omni Thinker with vision to send still images.")
        }
        if part.type == "image_url" { images += 1 }
      } else if part.type == "input_audio", part.text == nil, part.imageUrl == nil,
        let audio = part.inputAudio, ["user", "system", "developer"].contains(message.role)
      {
        waveforms.append(try Self.qwen3OmniWaveform(audio))
      } else {
        throw ChatConstraint.invalid(
          .messages,
          "Qwen3 Omni Thinker accepts text, still images and WAV audio in input messages.")
      }
    }
    let turn: Chat.Message
    if waveforms.isEmpty {
      turn = message.toChatMessage()
    } else if message.role == "user" {
      turn = .user(message.textContent, images: message.extractImages(), audios: waveforms)
    } else {
      turn = .system(message.textContent, images: message.extractImages(), audios: waveforms)
    }
    guard turn.images.count == images else {
      throw ChatConstraint.invalid(.messages, "Provide a readable still image for each image_url.")
    }
    try validateImageURLs(turn)
    return turn
  }

  private static func qwen3OmniWaveform(_ audio: InputAudioContent) throws -> UserInput.Audio {
    let prefix = "data:audio/wav;base64,"
    let encoded =
      audio.data.hasPrefix(prefix) ? String(audio.data.dropFirst(prefix.count)) : audio.data
    let headerSize = 12
    let typeOffset = 8
    guard audio.format.lowercased() == "wav", let data = Data(base64Encoded: encoded),
      data.count >= headerSize, data.starts(with: "RIFF".utf8),
      data.dropFirst(typeOffset).starts(with: "WAVE".utf8)
    else {
      throw ChatConstraint.invalid(
        .messages, "Provide base64-encoded WAV audio for Qwen3 Omni Thinker.")
    }
    return .data(data, format: "wav")
  }

  func glm4vMessages() throws -> [Chat.Message] {
    var imageCount = 0
    for message in messages {
      if case .invalid = message.content {
        throw ChatConstraint.invalid(.messages, "Provide text or content parts for GLM-4V.")
      }
      guard case .parts(let parts) = message.content else { continue }
      guard !parts.isEmpty, parts.allSatisfy(\.validImageOrText) else {
        throw ChatConstraint.invalid(.messages, "GLM-4V supports text and image_url parts only.")
      }
      let count = parts.count { $0.type == "image_url" }
      imageCount += count
      guard imageCount <= 1, count == 0 || message.role == "user" else {
        throw ChatConstraint.invalid(
          .messages, "GLM-4V accepts at most one image in a user message.")
      }
    }
    let turns = messages.map { $0.toChatMessage() }
    guard turns.reduce(0, { $0 + $1.images.count }) == imageCount else {
      throw ChatConstraint.invalid(.messages, "Provide a readable image for GLM-4V.")
    }
    return turns
  }

  func unlimitedOCRCropRequested() throws -> Bool {
    let key = "crop_to_patches"
    guard processorKwargs?.keys.allSatisfy({ $0 == key }) != false else {
      throw ChatConstraint.invalid(
        .cropToPatches, "Use the checkpoint's Unlimited-OCR crop settings.")
    }
    let overrides = [processorKwargs?[key], chatTemplateKwargs?[key]].compactMap(\.self)
    let values = overrides.compactMap { $0.value as? Bool }
    let requested = cropToPatches ?? values.first ?? false
    guard values.count == overrides.count, values.allSatisfy({ $0 == requested }) else {
      throw ChatConstraint.invalid(
        .cropToPatches, "Provide one consistent Unlimited-OCR crop option.")
    }
    return requested
  }

  func ocrMessage(unlimitedBase: Bool = false) throws -> Chat.Message {
    let family = unlimitedBase ? "Unlimited-OCR" : "DeepSeek-OCR"
    guard tools?.isEmpty != false, toolChoice == nil || toolChoice == .noTools else {
      throw ChatConstraint.invalid(.tools, "Send the \(family) page without tools.")
    }
    guard messages.count == 1, let message = messages.first, message.role == "user",
      message.tool_calls?.isEmpty != false, message.tool_call_id == nil,
      case .parts(let parts) = message.content
    else {
      throw ChatConstraint.invalid(
        .messages, "Send a single user message with one image for \(family).")
    }
    // Check the original parts before extracting images. Extraction omits invalid data URLs.
    guard parts.count(where: { $0.type == "image_url" }) == 1,
      parts.allSatisfy(\.validImageOrText)
    else {
      throw ChatConstraint.invalid(.messages, "Send one image_url and optional text for \(family).")
    }
    if unlimitedBase {
      return try Self.unlimitedOCRMessage(message, parts: parts)
    }
    let images = message.extractImages()
    guard images.count == 1 else {
      throw ChatConstraint.invalid(.messages, "Provide a readable image for \(family).")
    }
    return .user(message.textContent, images: images)
  }

  private static func unlimitedOCRMessage(_ message: Message, parts: [ContentPart]) throws
    -> Chat.Message
  {
    guard let url = parts.first(where: { $0.type == "image_url" })?.imageUrl?.url,
      url.hasPrefix("data:image/"), let delimiter = url.firstIndex(of: ","),
      let data = Data(base64Encoded: String(url[url.index(after: delimiter)...])),
      let source = CGImageSourceCreateWithData(data as CFData, nil),
      CGImageSourceGetCount(source) == 1
    else {
      throw ChatConstraint.invalid(
        .messages, "Embed one readable page in an Unlimited-OCR image data URL.")
    }
    guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as NSDictionary?,
      let width = properties[kCGImagePropertyPixelWidth] as? Int, width > 0,
      let height = properties[kCGImagePropertyPixelHeight] as? Int, height > 0,
      width <= UnlimitedOCRBase.maximumSourcePixels / height,
      let page = CIImage(data: data)
    else {
      throw ChatConstraint.invalid(
        .messages, "Use an Unlimited-OCR page within the source pixel limit.")
    }
    guard message.textContent.utf8.count <= UnlimitedOCRBase.maximumPromptBytes else {
      throw ChatConstraint.invalid(.messages, "Shorten the Unlimited-OCR page prompt.")
    }
    return .user(message.textContent, images: [.ciImage(page)])
  }
}
