//
//  ColQwen25InputPolicy.swift
//  SwiftLMCore
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

/// Image input bounds shared by the embedding host and its reservation.
public enum ColQwen25InputPolicy {
  public static let maximumSourceDimension = 4_096
  public static let maximumSourcePixels = maximumSourceDimension * maximumSourceDimension
}
