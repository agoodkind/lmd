//
//  ScoringError.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct ScoringError: LocalizedError {
  public let field: String
  public let message: String

  public init(_ field: String, _ message: String) {
    self.field = field
    self.message = message
  }

  public var errorDescription: String? { message }
}

// MARK: - ScoringContextLimit

public struct ScoringContextLimit: Error {
  public let message: String
}
