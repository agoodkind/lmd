//
//  DraftModelRef.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import MLXLMCommon

private let log = AppLogger.logger(category: "DraftModelRef")

struct DraftModelRef: @unchecked Sendable {
  let model: any LanguageModel
}

// MARK: - ModelContainer

extension ModelContainer {
  func extractDraftModel() async -> DraftModelRef {
    await perform { context in
      log.debug("draft.model_selected")
      return DraftModelRef(model: context.model)
    }
  }
}
