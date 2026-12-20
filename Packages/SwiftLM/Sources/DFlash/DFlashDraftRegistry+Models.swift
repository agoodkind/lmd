//
//  DFlashDraftRegistry+Models.swift
//  DFlash
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels
import MLXLLM

private let log = AppLogger.logger(category: "DFlashDraftRegistryModels")

extension DFlashDraftRegistry {
  static let additionalDrafts = [
    "flint": FlintConfiguration.dflash2Draft,
    "Qwen4-35B-A3B": "RadixArk/Qwen4-35B-A3B-Dflash2",
    "Qwen3.8-27B": "incoai/Qwen3.8-27B-DFlash2",
    "Qwen3.8-Flash-Next": Qwen4ExpConfiguration.dflash2Draft,
    "Qwen3.6-35B-A3B": Qwen35MoEDraft.qwen36.identifier,
    "Qwen3.5-122B-A10B": Qwen35MoEDraft.ornith.identifier,
    "Ornith-1.5-122B": Qwen35MoEDraft.ornith.identifier,
  ]
}
