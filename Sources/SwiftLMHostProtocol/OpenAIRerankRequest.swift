//
//  OpenAIRerankRequest.swift
//  SwiftLMHostProtocol
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-17.
//  Copyright © 2026, all rights reserved.
//

import Foundation

public struct OpenAIRerankRequest: Decodable, Sendable {
  public static let path = "/v1/rerank"
  private static let maximumDocuments = 64

  public let model: String
  public let query: String
  public let documents: [Document]
  public let topN: Int?
  public let returnDocuments: Bool
  public let instruction: String?

  private enum CodingKeys: String, CodingKey {
    case documents
    case instruction
    case model
    case query
    case returnDocuments = "return_documents"
    case topN = "top_n"
  }

  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    model = try values.decode(String.self, forKey: .model)
    query = try values.decode(String.self, forKey: .query)
    var source = try values.nestedUnkeyedContainer(forKey: .documents)
    var parsed: [Document] = []
    while !source.isAtEnd {
      guard parsed.count < Self.maximumDocuments else { throw Failure.documents }
      parsed.append(try source.decode(Document.self))
    }
    documents = parsed
    topN = try values.decodeIfPresent(Int.self, forKey: .topN)
    returnDocuments = try values.decodeIfPresent(Bool.self, forKey: .returnDocuments) ?? false
    instruction = try values.decodeIfPresent(String.self, forKey: .instruction)
  }

  public func validate() throws {
    guard !query.isEmpty else { throw Failure.query }
    guard !documents.isEmpty, documents.allSatisfy({ !$0.isEmpty })
    else { throw Failure.documents }
    if let topN, topN <= 0 { throw Failure.topN }
    guard instruction == nil else { throw Failure.instruction }
  }

  public enum Failure: String, Error, LocalizedError {
    case documents
    case instruction
    case query
    case topN
    case workLimit

    public var errorDescription: String? {
      switch self {
      case .documents: "Provide between 1 and 64 nonempty text or inline image documents."
      case .instruction: "ColQwen2.5 does not accept reranking instructions."
      case .query: "Provide a nonempty reranking query."
      case .topN: "Provide a positive top_n."
      case .workLimit: "The query and documents exceed the ColQwen2.5 reranking budget."
      }
    }
  }

  public enum Document: Codable, Equatable, Sendable {
    case image(String)
    case text(String)

    public init(from decoder: any Decoder) throws {
      let value = try decoder.singleValueContainer()
      do {
        self = .text(try value.decode(String.self))
      } catch DecodingError.typeMismatch {
        let item = try value.decode([String: String].self)
        guard item.count == 1 else { throw Failure.documents }
        if let text = item["text"] {
          self = .text(text)
        } else if let image = item["image"] {
          self = .image(image)
        } else {
          throw Failure.documents
        }
      }
    }

    public func encode(to encoder: any Encoder) throws {
      var value = encoder.singleValueContainer()
      switch self {
      case .image(let image): try value.encode(["image": image])
      case .text(let text): try value.encode(["text": text])
      }
    }

    private var content: String {
      switch self {
      case .image(let image): image
      case .text(let text): text
      }
    }

    var isEmpty: Bool {
      content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public func embeddingItem() throws -> OpenAIEmbeddingRequest.Item {
      switch self {
      case .image(let image): try OpenAIEmbeddingRequest.Item(text: nil, image: image)
      case .text(let text): try OpenAIEmbeddingRequest.Item(text: text)
      }
    }
  }

  public struct Response: Encodable {
    public let model: String
    public let results: [Result]

    public init(model: String, results: [Result]) {
      self.model = model
      self.results = results
    }
  }

  public struct Result: Encodable {
    public let index: Int
    public let relevanceScore: Double
    public let document: Document?

    public init(index: Int, relevanceScore: Double, document: Document?) {
      self.index = index
      self.relevanceScore = relevanceScore
      self.document = document
    }

    private enum CodingKeys: String, CodingKey {
      case document
      case index
      case relevanceScore = "relevance_score"
    }
  }
}
