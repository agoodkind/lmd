//
//  KimiK2TokenizerLoader+SwiftLM.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import LMDModels

private let log = AppLogger.logger(category: "KimiK2TokenizerLoader")

extension KimiK2TokenizerLoader {
  init(_ loader: TransformersTokenizerLoader) {
    self.init(loader, log: log)
  }
}
