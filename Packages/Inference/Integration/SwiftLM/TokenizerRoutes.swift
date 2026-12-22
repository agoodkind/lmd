//
//  TokenizerRoutes.swift
//  SwiftLM
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-21.
//  Copyright © 2026, all rights reserved.
//

import AppLogger
import Foundation
import HTTPTypes
import Hummingbird
import LMDServing
import MLXLMCommon
import NIOCore

private let log = AppLogger.logger(category: "TokenizerRoutes")

func registerTokenizerRoutes(_ router: Router<ConnectionRequestContext>, container: ModelContainer)
{
  for path in ["/tokenize", "/detokenize"] {
    router.post(RouterPath(path)) { request, _ -> Response in
      do {
        let data = try await collectBody(request)
        let tokenizer = await container.tokenizer
        let output = try tokenizerOutput(
          data: data, tokenizer: tokenizer, decode: path == "/detokenize")
        return Response(
          status: .ok,
          headers: jsonHeaders(),
          body: .init(byteBuffer: ByteBuffer(bytes: output)))
      } catch let error as DecodingError {
        return invalidRequestResponse(error)
      } catch {
        return Response(
          status: .badRequest,
          headers: jsonHeaders(),
          body: .init(byteBuffer: ByteBuffer(string: errorJSON(error))))
      }
    }
  }
}
