//
//  D1ModelLoader.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXDecisions
import MLXLMCommon

public enum D1ModelLoader {
  public static func supportsD1(configuration: Data) throws -> Bool {
    let descriptor = try JSONDecoder.json5().decode(DecisionDescriptor.self, from: configuration)
    guard descriptor.isDecision else { return false }
    guard descriptor.isSupported else {
      throw DecisionError.unsupportedModel(descriptor.unsupportedMessage)
    }
    return true
  }
}
