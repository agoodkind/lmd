//
//  CheckpointFlag.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

struct CheckpointFlag: Decodable {
  let value: Bool

  init(from decoder: Decoder) throws {
    value = try decoder.singleValueContainer().decode(Bool.self)
  }
}
