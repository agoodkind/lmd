//
//  Qwen3OmniVideoPositions.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLXLMCommon

enum Qwen3OmniVideoPositions {
  /// The checkpoint sets the number of positions per second. Frame positions can be fractional.
  static func axes(
    tokens: Int,
    span: Range<Int>,
    grid: THW,
    merge: Int,
    temporalStep: Float
  ) -> [[Float]] {
    let rows = grid.h / merge
    let columns = grid.w / merge
    let grids = grid.t
    let prefix = (0..<span.lowerBound).map(Float.init)
    var temporal = prefix
    var vertical = prefix
    var horizontal = prefix
    let start = Float(span.lowerBound)
    for index in 0..<grids {
      for row in 0..<rows {
        for column in 0..<columns {
          temporal.append(start + Float(index) * temporalStep)
          vertical.append(start + Float(row))
          horizontal.append(start + Float(column))
        }
      }
    }
    let next = start + max(Float(grids - 1) * temporalStep, Float(max(rows, columns) - 1)) + 1
    let suffix = (0..<(tokens - span.upperBound)).map { next + Float($0) }
    return [temporal + suffix, vertical + suffix, horizontal + suffix]
  }
}
