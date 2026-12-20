//
//  PrefillNetwork.swift
//  LMDServing
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import Foundation
import MLX

struct PrefillNetwork {
  typealias Tensor = CoreMLProgram.Tensor
  typealias Failure = CoreMLPrefill.Failure

  private enum Axis {
    static let sequence = 2
    static let channel = 3
    static let inputWidth = 2
    static let batch = 0
    static let head = 1
  }

  private static let matrixRank = 2

  let graph: CoreMLProgram
  let config: CoreMLPrefillExporter.Configuration
  let length: Int
  let tensors: [String: MLXArray]

  func weight(_ path: String, shape: [Int], bias: Bool = false) throws -> Tensor {
    try Task.checkCancellation()
    let name = path + (bias ? ".bias" : ".weight")
    guard let raw = tensors[name] else { throw Failure("Missing \(name).") }
    let value: MLXArray
    if raw.dtype == .uint32, !bias, let quantization = config.quantization,
      shape.count == Self.matrixRank
    {
      let rows = shape[0]
      let width = shape[1]
      guard width.isMultiple(of: quantization.groupSize),
        raw.shape == [rows, width * quantization.bits / UInt32.bitWidth],
        let scales = tensors[path + ".scales"], let biases = tensors[path + ".biases"],
        scales.shape == [rows, width / quantization.groupSize], biases.shape == scales.shape,
        scales.dtype == biases.dtype, [.float16, .float32, .bfloat16].contains(scales.dtype)
      else {
        throw Failure("Check packed affine dimensions and scales for \(name).")
      }
      value = dequantized(
        raw,
        scales: scales,
        biases: biases,
        groupSize: quantization.groupSize,
        bits: quantization.bits,
        dtype: .float16,
        stream: .cpu
      )
    } else {
      guard raw.shape == shape, [.float16, .bfloat16, .float32].contains(raw.dtype) else {
        throw Failure("Expected \(name) with shape \(shape) and floating-point weights.")
      }
      value = raw.asType(.float16, stream: .cpu)
    }
    guard value.shape == shape else { throw Failure("Unexpected decoded dimensions for \(name).") }
    guard isFinite(value, stream: .cpu).all(stream: .cpu).item(Bool.self) else {
      throw Failure("Check \(name) for weights outside the finite FP16 range.")
    }
    let bytes = value.asData(access: .noCopyIfContiguous)
    return try graph.weight(shape, bytes.data)
  }

  func reshape(_ input: Tensor, _ shape: [Int]) -> Tensor {
    graph.op("reshape", ["x": input, "shape": graph.vector(shape)], shape, kind: input.kind)
  }

  func transpose(_ input: Tensor) -> Tensor {
    let order = [Axis.batch, Axis.sequence, Axis.head, Axis.channel]
    return graph.op(
      "transpose",
      ["x": input, "perm": graph.vector(order)],
      order.map { input.shape[$0] }
    )
  }

  func linear(_ x: Tensor, _ name: String, _ count: Int, bias: Bool = false) throws -> Tensor {
    let weights = try weight(name, shape: [count, x.shape[Axis.inputWidth]])
    var args = ["x": x, "weight": weights]
    if bias { args["bias"] = try weight(name, shape: [count], bias: true) }
    return graph.op("linear", args, [1, length, count])
  }

  func norm(_ x: Tensor, _ name: String) throws -> Tensor {
    let axis = x.shape.count - 1
    let scale = try weight(name, shape: [x.shape[axis]])
    var reduced = x.shape
    reduced[axis] = 1
    let wide = graph.cast(x, to: .float)
    let squared = graph.op("mul", ["x": wide, "y": wide], x.shape, kind: .float)
    let mean = graph.op(
      "reduce_mean",
      [
        "x": squared, "axes": graph.vector([axis]),
        "keep_dims": graph.boolean(true),
      ],
      reduced,
      kind: .float
    )
    let inverse = graph.op(
      "rsqrt",
      ["x": mean, "epsilon": graph.scalar(config.epsilon, kind: .float)],
      reduced,
      kind: .float
    )
    let normalized = graph.op("mul", ["x": wide, "y": inverse], x.shape, kind: .float)
    return graph.op("mul", ["x": graph.cast(normalized, to: .half), "y": scale], x.shape)
  }

  func lookup(_ table: Tensor, _ indices: Tensor) -> Tensor {
    graph.op(
      "gather",
      [
        "x": table, "indices": indices, "axis": graph.number(0),
        "batch_dims": graph.number(0),
      ],
      [1, length, table.shape[1]]
    )
  }

  func angles(_ indices: Tensor, _ function: (Float) -> Float) throws -> Tensor {
    let width = config.rotaryWidth / CoreMLPrefillExporter.rotaryPair
    let frequencies = (0..<width).map { pow(config.theta, -Float($0) / Float(width)) }
    var values = [Float16]()
    for position in 0..<length {
      for frequency in frequencies { values.append(Float16(function(Float(position) * frequency))) }
    }
    let table = try graph.weight([length, width], values.withUnsafeBytes { Data($0) })
    return reshape(lookup(table, indices), [1, 1, length, width])
  }

  func rotate(_ input: Tensor, _ cosine: Tensor, _ sine: Tensor) -> Tensor {
    let rotary = slice(input, axis: Axis.channel, range: 0..<config.rotaryWidth)
    let (first, second) = graph.halves(rotary)
    func product(_ x: Tensor, _ y: Tensor) -> Tensor {
      graph.op("mul", ["x": x, "y": y], x.shape)
    }
    let left = graph.op(
      "sub",
      ["x": product(first, cosine), "y": product(second, sine)],
      first.shape
    )
    let right = graph.op(
      "add",
      ["x": product(first, sine), "y": product(second, cosine)],
      first.shape
    )
    let rotated = graph.join(left, right, shape: rotary.shape)
    if config.rotaryWidth == config.width { return rotated }
    let tail = slice(input, axis: Axis.channel, range: config.rotaryWidth..<config.width)
    return graph.join(rotated, tail, shape: input.shape)
  }

  func repeatHeads(_ x: Tensor) -> Tensor {
    let groups = config.numAttentionHeads / config.numKeyValueHeads
    guard groups > 1 else { return x }
    let expanded = reshape(x, [1, config.numKeyValueHeads, 1, length, config.width])
    let repeated = graph.op(
      "tile",
      ["x": expanded, "reps": graph.vector([1, 1, groups, 1, 1])],
      [1, config.numKeyValueHeads, groups, length, config.width]
    )
    return reshape(repeated, [1, config.numAttentionHeads, length, config.width])
  }
}

// MARK: - Attention

extension PrefillNetwork {
  private func attentionProduct(_ x: Tensor, _ y: Tensor, transpose: Bool, shape: [Int]) -> Tensor {
    graph.op(
      "matmul",
      [
        "x": x, "y": y,
        "transpose_x": graph.boolean(false), "transpose_y": graph.boolean(transpose),
      ],
      shape,
      kind: .float
    )
  }

  private func causalMask(keys: Tensor, rows: Tensor, count: Int) -> Tensor {
    graph.op(
      "less_equal",
      ["x": keys, "y": rows],
      [1, 1, count, keys.shape[Axis.channel]],
      kind: .bool
    )
  }

  private func slice(_ input: Tensor, axis: Int, range: Range<Int>) -> Tensor {
    if range == 0..<input.shape[axis] { return input }
    var begin = Array(repeating: 0, count: input.shape.count)
    var end = input.shape
    var shape = input.shape
    begin[axis] = range.lowerBound
    end[axis] = range.upperBound
    shape[axis] = range.count
    return graph.op(
      "slice_by_index",
      ["x": input, "begin": graph.vector(begin), "end": graph.vector(end)],
      shape,
      kind: input.kind
    )
  }

  private func singleTileAttention(
    _ queryTensor: Tensor,
    _ keyTensor: Tensor,
    _ valueTensor: Tensor,
    mask: Tensor
  ) -> Tensor {
    let heads = config.numAttentionHeads
    let scores = [1, heads, length, length]
    let queries = graph.cast(queryTensor, to: .float)
    let keys = graph.cast(repeatHeads(keyTensor), to: .float)
    let raw = attentionProduct(queries, keys, transpose: true, shape: scores)
    let scale = graph.scalar(1 / sqrt(Float(config.width)), kind: .float)
    let scaled = graph.op("mul", ["x": raw, "y": scale], scores, kind: .float)
    let masked = graph.op(
      "select",
      [
        "cond": mask, "a": scaled,
        "b": graph.scalar(-.infinity, kind: .float),
      ],
      scores,
      kind: .float
    )
    let probabilities = graph.op(
      "softmax",
      ["x": masked, "axis": graph.number(Axis.channel)],
      scores,
      kind: .float
    )
    let values = graph.cast(repeatHeads(valueTensor), to: .float)
    let context = attentionProduct(
      probabilities,
      values,
      transpose: false,
      shape: queryTensor.shape
    )
    return reshape(transpose(graph.cast(context, to: .half)), [1, length, heads * config.width])
  }

  private func tiledAttention(
    _ queryTensor: Tensor,
    _ keyTensor: Tensor,
    _ valueTensor: Tensor,
    positions: Tensor
  ) -> Tensor {
    let heads = config.numAttentionHeads
    let keys = graph.cast(repeatHeads(keyTensor), to: .float)
    let values = graph.cast(repeatHeads(valueTensor), to: .float)
    let scale = graph.scalar(1 / sqrt(Float(config.width)), kind: .float)
    let maskedScore = graph.scalar(-.infinity, kind: .float)
    // Keep both matrix products and the masked softmax in FP32. A half-precision
    // value product corrupted the context on Apple silicon with 64-token prompts.
    let queryRows = CoreMLPrefillExporter.attentionQueryRows
    let tiles = stride(from: 0, to: length, by: queryRows).map { start in
      let end = min(start + queryRows, length)
      let count = end - start
      let queries = slice(queryTensor, axis: Axis.sequence, range: start..<end)
      let rows = slice(positions, axis: 1, range: start..<end)
      let queryPositions = reshape(rows, [1, 1, count, 1])
      // CoreMLPrefill supplies increasing positions. Keys after the last query
      // in this tile have zero probability for every row.
      let keyPrefix = slice(positions, axis: 1, range: 0..<end)
      let keyPositions = reshape(keyPrefix, [1, 1, 1, end])
      let mask = causalMask(keys: keyPositions, rows: queryPositions, count: count)
      let scores = [1, heads, count, end]
      let raw = attentionProduct(
        graph.cast(queries, to: .float),
        slice(keys, axis: Axis.sequence, range: 0..<end),
        transpose: true,
        shape: scores
      )
      let scaled = graph.op("mul", ["x": raw, "y": scale], scores, kind: .float)
      let masked = graph.op(
        "select",
        ["cond": mask, "a": scaled, "b": maskedScore],
        scores,
        kind: .float
      )
      let probabilities = graph.op(
        "softmax",
        ["x": masked, "axis": graph.number(Axis.channel)],
        scores,
        kind: .float
      )
      let context = attentionProduct(
        probabilities,
        slice(values, axis: Axis.sequence, range: 0..<end),
        transpose: false,
        shape: queries.shape
      )
      return graph.cast(context, to: .half)
    }
    let context = graph.join(tiles, axis: Axis.sequence, shape: queryTensor.shape)
    return reshape(transpose(context), [1, length, heads * config.width])
  }
}

// MARK: - Graph construction

extension PrefillNetwork {
  func construct(stage: CoreMLPrefill.SplitStage? = nil) throws {
    let activation = [1, length, config.hiddenSize]
    if stage == .projections {
      let source = graph.input("normalized", activation, kind: .half)
      for projection in CoreMLPrefill.SplitStage.projectionNames {
        graph.output(
          try linear(
            source,
            "model.layers.0.self_attn.\(projection)_proj",
            projectionWidth(projection),
            bias: true
          ),
          as: projection
        )
      }
      return
    }
    let input: Tensor
    if stage == .tail {
      input = graph.input("residual", activation, kind: .half)
    } else {
      let ids = graph.input("input_ids", [1, length])
      let table = try weight("model.embed_tokens", shape: [config.vocabSize, config.hiddenSize])
      input = lookup(table, ids)
    }
    if stage == .head {
      graph.output(input, as: "residual")
      graph.output(try norm(input, "model.layers.0.input_layernorm"), as: "normalized")
      return
    }
    try constructLayers(input: input, split: stage == .tail)
  }

  private func constructLayers(input: Tensor, split: Bool) throws {
    let positions = graph.input("position_ids", [1, length])
    var hidden = input
    let cosine = try angles(positions, cos)
    let sine = try angles(positions, sin)
    // Keep the verified Core ML graph and shared mask for a prefix that fits one tile.
    let mask: Tensor?
    if length <= CoreMLPrefillExporter.attentionQueryRows {
      let queryPositions = reshape(positions, [1, 1, length, 1])
      let keyPositions = reshape(positions, [1, 1, 1, length])
      mask = causalMask(keys: keyPositions, rows: queryPositions, count: length)
    } else {
      mask = nil
    }

    for index in 0..<config.numHiddenLayers {
      let layer = "model.layers.\(index)"
      let splitLayer = split && index == 0
      let source = splitLayer ? hidden : try norm(hidden, layer + ".input_layernorm")
      let prefix = layer + ".self_attn."
      let bias = config.modelType == "qwen2" || config.attentionBias?.enabled == true
      func project(_ name: String, heads: Int) throws -> Tensor {
        let projected =
          splitLayer
          ? graph.input(name, [1, length, heads * config.width], kind: .half)
          : try linear(source, prefix + name + "_proj", heads * config.width, bias: bias)
        var x = reshape(projected, [1, length, heads, config.width])
        if config.normalizeQueryKey, name != "v" { x = try norm(x, prefix + name + "_norm") }
        return transpose(x)
      }
      let keyTensor = try rotate(project("k", heads: config.numKeyValueHeads), cosine, sine)
      let valueTensor = try project("v", heads: config.numKeyValueHeads)
      graph.output(keyTensor, as: "key_\(index)")
      graph.output(valueTensor, as: "value_\(index)")

      // MLX computes the suffix logits. The last layer only needs to populate its cache.
      if index == config.numHiddenLayers - 1 { break }
      let heads = config.numAttentionHeads
      let query: Tensor
      let outputGate: Tensor?
      if config.qwen35 {
        (query, outputGate) = try gatedQuery(source: source, prefix: prefix, bias: bias)
      } else {
        query = try project("q", heads: heads)
        outputGate = nil
      }
      let queryTensor = rotate(query, cosine, sine)
      var context: Tensor
      if let mask {
        context = singleTileAttention(queryTensor, keyTensor, valueTensor, mask: mask)
      } else {
        context = tiledAttention(queryTensor, keyTensor, valueTensor, positions: positions)
      }
      if let outputGate {
        let gate = graph.op("sigmoid", ["x": outputGate], outputGate.shape)
        context = graph.op("mul", ["x": context, "y": gate], context.shape)
      }
      hidden = try feedForward(hidden: hidden, context: context, layer: layer)
    }
  }

  private func gatedQuery(source: Tensor, prefix: String, bias: Bool) throws -> (Tensor, Tensor) {
    let heads = config.numAttentionHeads
    let projected = try linear(
      source,
      prefix + "q_proj",
      CoreMLPrefillExporter.projectionPair * heads * config.width,
      bias: bias
    )
    let pair = reshape(
      projected,
      [1, length, heads, CoreMLPrefillExporter.projectionPair * config.width]
    )
    let (queries, gate) = graph.halves(pair)
    let query = transpose(try norm(queries, prefix + "q_norm"))
    let outputGate = reshape(gate, [1, length, heads * config.width])
    return (query, outputGate)
  }

  private func feedForward(hidden: Tensor, context: Tensor, layer: String) throws -> Tensor {
    let prefix = layer + ".self_attn."
    let output = try linear(
      context,
      prefix + "o_proj",
      config.hiddenSize,
      bias: config.attentionBias?.enabled == true
    )
    let residual = graph.op("add", ["x": hidden, "y": output], hidden.shape)
    let post = try norm(residual, layer + ".post_attention_layernorm")
    func mlp(_ input: Tensor, _ name: String, _ width: Int) throws -> Tensor {
      try linear(
        input,
        layer + ".mlp." + name + "_proj",
        width,
        bias: config.mlpBias?.enabled == true
      )
    }
    let gate = try mlp(post, "gate", config.intermediateSize)
    let up = try mlp(post, "up", config.intermediateSize)
    let activated = graph.op("silu", ["x": gate], gate.shape)
    let features = graph.op("mul", ["x": activated, "y": up], gate.shape)
    let down = try mlp(features, "down", config.hiddenSize)
    return graph.op("add", ["x": residual, "y": down], residual.shape)
  }

  private func projectionWidth(_ name: String) -> Int {
    (name == "q" ? config.numAttentionHeads : config.numKeyValueHeads) * config.width
  }
}
