//
//  DraftModelRef.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import ArgumentParser
import Foundation
import LMDModels
import MLXLLM
import MLXLMCommon

private let log = AppLogger.logger(category: "DraftModelRef")

struct DraftModelRef: @unchecked Sendable {
  let model: any LanguageModel
  let snapshotDirectory: URL?

  init(context: ModelContext) {
    model = context.model
    let configuration = context.configuration
    if type(of: model) == Qwen2Model.self,
      case .directory(let directory) = configuration.id, configuration.tokenizerSource == nil
    {
      snapshotDirectory = directory
    } else {
      snapshotDirectory = nil
    }
  }

  func validate(activeDisk: Bool) throws {
    guard !(model is DeepseekV4Model), !(model is DeepseekV41Model),
      !(model is MiniMaxM3Model), !(model is GLM5NextModel)
    else {
      throw ValidationError("Use the indexed text model without speculative decoding.")
    }
    if activeDisk { try validateActiveAttentionModel(model) }
  }
}

// MARK: - ModelContainer

extension ModelContainer {
  func extractDraftModel() async -> DraftModelRef {
    await perform { context in
      log.debug("draft.model_selected")
      return DraftModelRef(context: context)
    }
  }
}
