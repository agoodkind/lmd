//
//  GlmOcr+Recognition.swift
//  MLXVLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-22.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon

extension GlmOcrProcessor {
  private static func isImage(_ part: MLXLMCommon.Message) -> Bool {
    let type = part["type"] as? String
    return type == "image" || type == "image_url"
  }

  private static func isText(_ part: MLXLMCommon.Message) -> Bool {
    let type = part["type"] as? String
    return type == "text" || type == "input_text"
  }

  public static func recognitionMessages(
    for input: UserInput, tokenizer: any Tokenizer, imageOnlyPrompt: String?
  ) -> [MLXLMCommon.Message] {
    var messages = GlmOcrMessageGenerator().generate(
      from: input.removingSpecialTokenLabels(using: tokenizer))
    guard let imageOnlyPrompt, !input.images.isEmpty,
      let index = messages.lastIndex(where: { $0["role"] as? String == "user" }),
      let parts = messages[index]["content"] as? [MLXLMCommon.Message],
      parts.contains(where: isImage)
    else { return messages }

    for part in parts where isText(part) {
      guard let text = part["text"] as? String, text.allSatisfy(\.isWhitespace) else {
        return messages
      }
    }
    // GLM-OCR expects the recognition instruction after the image markers.
    var content = parts.filter { !isText($0) }
    content.append(["type": "text", "text": imageOnlyPrompt])
    messages[index]["content"] = content
    return messages
  }
}

// MARK: - GlmOcr

extension GlmOcr {
  static func recognitionStopIDs(using tokenizer: any Tokenizer, vocabularySize: Int) -> Set<Int> {
    let markers = [
      "<|user|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|endofassistant|>",
    ]
    let unknown = tokenizer.unknownTokenId
    return Set(
      markers.compactMap { marker -> Int? in
        guard let id = tokenizer.convertTokenToId(marker), id != unknown,
          id >= 0, id < vocabularySize, tokenizer.convertIdToToken(id) == marker,
          tokenizer.encode(text: marker, addSpecialTokens: false) == [id],
          tokenizer.decode(tokenIds: [id], skipSpecialTokens: false) == marker
        else { return nil }
        return id
      }
    )
  }
}
