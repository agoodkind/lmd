//
//  QwenAudioMessages.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import MLXLMCommon
import MLXVLM

struct QwenAudioMessages: MessageGenerator {
  func generate(message: Chat.Message) -> Message {
    var output = Qwen2VLMessageGenerator().generate(message: message)
    let clips = message.audios.map { _ in ["type": "audio"] }
    if let content = output["content"] as? [[String: String]] {
      output["content"] = clips + content
    }
    return output
  }
}
