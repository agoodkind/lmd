//
//  InklingTextModel.swift
//  LMDModels
//
//  Created by Alexander Goodkind <alex@goodkind.io> on 2026-12-20.
//  Copyright © 2026, all rights reserved.
//

import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

private let keyValueCount = 2
private let cacheSlots = 4
private let sequenceAxis = 2
private let feedForwardSlot = 3
private let attentionSlot = 2
private let matrixRank = 2

struct InklingTextConfiguration: Decodable {
  let hiddenSize: Int
  let layers: Int
  let vocabulary: Int
  let unpaddedVocabulary: Int?
  let fullHeads: Int
  let fullKVHeads: Int
  let fullHeadDim: Int
  let slidingHeads: Int
  let slidingKVHeads: Int
  let slidingHeadDim: Int
  let window: Int
  let layerTypes: [String]
  let mlpLayerTypes: [String]
  let relativeWidth: Int
  let relativeExtent: Int
  let logFloor: Int?
  let logAlpha: Float
  let kernel: Int
  let mlpWidth: Int
  let epsilon: Float
  let normalizeEmbedding: Bool
  let tied: Bool
  let logitDivisor: Float
  let maxPositions: Int
  let routedExperts: Int?
  let sharedExperts: Int?
  let expertsPerToken: Int?
  let expertWidth: Int?
  let routeScale: Float?

  var firstSparseLayer: Int? { mlpLayerTypes.firstIndex { $0 != "dense" } }

  enum CodingKeys: String, CodingKey {
    case hiddenSize = "hidden_size"
    case layers = "num_hidden_layers"
    case vocabulary = "vocab_size"
    case unpaddedVocabulary = "unpadded_vocab_size"
    case fullHeads = "num_attention_heads"
    case fullKVHeads = "num_key_value_heads"
    case fullHeadDim = "head_dim"
    case slidingHeads = "swa_num_attention_heads"
    case slidingKVHeads = "swa_num_key_value_heads"
    case slidingHeadDim = "swa_head_dim"
    case window = "sliding_window_size"
    case layerTypes = "layer_types"
    case mlpLayerTypes = "mlp_layer_types"
    case relativeWidth = "d_rel"
    case relativeExtent = "rel_extent"
    case logFloor = "log_scaling_n_floor"
    case logAlpha = "log_scaling_alpha"
    case kernel = "sconv_kernel_size"
    case mlpWidth = "dense_intermediate_size"
    case epsilon = "rms_norm_eps"
    case normalizeEmbedding = "use_embed_norm"
    case tied = "tie_word_embeddings"
    case logitDivisor = "logits_mup_width_multiplier"
    case maxPositions = "max_position_embeddings"
    case routedExperts = "n_routed_experts"
    case sharedExperts = "n_shared_experts"
    case expertsPerToken = "num_experts_per_tok"
    case expertWidth = "intermediate_size"
    case routeScale = "route_scale"
  }

  func validate() throws {
    guard hiddenSize > 0, vocabulary > 0, layers > 0, mlpWidth > 0, maxPositions > 0,
      layerTypes.count == layers, mlpLayerTypes.count == layers,
      layerTypes.allSatisfy({ $0 == "full_attention" || $0 == "hybrid_sliding" }),
      mlpLayerTypes.allSatisfy({ $0 == "dense" || $0 == "moe" || $0 == "sparse" }),
      (1...vocabulary).contains(unpaddedVocabulary ?? vocabulary),
      kernel > 0, window > 0, relativeWidth > 0, relativeExtent > 0,
      (logFloor ?? 1) > 0, logAlpha.isFinite, logAlpha >= 0,
      epsilon.isFinite, epsilon > 0, logitDivisor.isFinite, logitDivisor > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the first-generation Inkling decoder settings.")
    }
    for (heads, keys, width) in [
      (fullHeads, fullKVHeads, fullHeadDim), (slidingHeads, slidingKVHeads, slidingHeadDim),
    ] {
      guard heads > 0, keys > 0, heads.isMultiple(of: keys), width > 0,
        width <= Int(Int32.max) / heads, relativeWidth <= Int(Int32.max) / heads
      else {
        throw ModelFactoryError.invalidConfiguration(
          "Check the Inkling attention head dimensions.")
      }
      let projectionWidth = (heads + keyValueCount * keys) * width + heads * relativeWidth
      guard projectionWidth <= Int32.max else {
        throw ModelFactoryError.invalidConfiguration(
          "The Inkling attention projection exceeds the tensor limit.")
      }
    }
  }

  func sparseGeometry() throws -> InklingSparseGeometry? {
    guard mlpLayerTypes.contains(where: { $0 != "dense" }) else { return nil }
    guard let routedExperts, let sharedExperts, let expertsPerToken, let expertWidth,
      let routeScale, routedExperts > 0, sharedExperts > 0,
      routedExperts <= Int(Int32.max) - sharedExperts,
      (1...routedExperts).contains(expertsPerToken), expertWidth > 0,
      expertWidth <= Int(Int32.max) / sharedExperts,
      routeScale.isFinite, routeScale > 0
    else {
      throw ModelFactoryError.invalidConfiguration(
        "Check the Inkling routed and shared expert settings.")
    }
    return InklingSparseGeometry(
      hidden: hiddenSize,
      intermediate: expertWidth,
      routed: routedExperts,
      shared: sharedExperts,
      topK: expertsPerToken,
      routeScale: routeScale)
  }
}

// MARK: - InklingDenseLayerCache

final class InklingDenseLayerCache {
  let attention: KVCacheSimple
  let convolutions: ArraysCache

  init(
    attention: KVCacheSimple = KVCacheSimple(),
    convolutions: ArraysCache = ArraysCache(size: cacheSlots)
  ) {
    self.attention = attention
    self.convolutions = convolutions
  }

}

// MARK: - InklingTextConvolution

private final class InklingTextConvolution: Module {
  @ModuleInfo(key: "conv") var convolution: Conv1d
  let stateLength: Int
  let slot: Int

  init(channels: Int, kernel: Int, slot: Int) {
    stateLength = kernel - 1
    self.slot = slot
    _convolution.wrappedValue = Conv1d(
      inputChannels: channels,
      outputChannels: channels,
      kernelSize: kernel,
      groups: channels,
      bias: false)
    super.init()
  }

  func callAsFunction(_ input: MLXArray, cache: InklingDenseLayerCache) -> MLXArray {
    let values = input.asType(.float32)
    let window: MLXArray
    if stateLength > 0 {
      let initial =
        cache.convolutions[slot]
        ?? MLXArray.zeros([input.dim(0), stateLength, input.dim(sequenceAxis)], dtype: .float32)
      window = concatenated([initial, values], axis: 1)
      cache.convolutions[slot] = contiguous(window[0..., input.dim(1)..., 0...])
    } else {
      window = values
    }
    let mixed = convolution(window.asType(convolution.weight.dtype)).asType(.float32)
    return (mixed + values).asType(input.dtype)
  }
}

// MARK: - InklingDenseAttention

private final class InklingDenseAttention: Module {
  @ModuleInfo(key: "qkvr_proj") var qkvr: Linear
  @ModuleInfo(key: "o_proj") var output: Linear
  @ModuleInfo(key: "k_sconv") var keyConv: InklingTextConvolution
  @ModuleInfo(key: "v_sconv") var valueConv: InklingTextConvolution
  @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
  @ParameterInfo(key: "rel_proj") var relative: MLXArray

  let heads: Int
  let kvHeads: Int
  let headDim: Int
  let relativeWidth: Int
  let extent: Int
  let window: Int?
  let logFloor: Int?
  let logAlpha: Float

  init(_ config: InklingTextConfiguration, sliding: Bool) {
    heads = sliding ? config.slidingHeads : config.fullHeads
    kvHeads = sliding ? config.slidingKVHeads : config.fullKVHeads
    headDim = sliding ? config.slidingHeadDim : config.fullHeadDim
    relativeWidth = config.relativeWidth
    extent = sliding ? config.window : config.relativeExtent
    window = sliding ? config.window : nil
    logFloor = sliding ? nil : config.logFloor
    logAlpha = config.logAlpha
    _qkvr.wrappedValue = Linear(
      config.hiddenSize,
      (heads + keyValueCount * kvHeads) * headDim + heads * relativeWidth,
      bias: false)
    _output.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: false)
    _keyConv.wrappedValue = InklingTextConvolution(
      channels: kvHeads * headDim, kernel: config.kernel, slot: 0)
    _valueConv.wrappedValue = InklingTextConvolution(
      channels: kvHeads * headDim, kernel: config.kernel, slot: 1)
    _queryNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.epsilon)
    _keyNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.epsilon)
    _relative.wrappedValue = MLXArray.zeros([relativeWidth, extent])
    super.init()
  }

  func callAsFunction(_ input: MLXArray, cache: InklingDenseLayerCache) -> MLXArray {
    let batch = input.dim(0)
    let length = input.dim(1)
    let queryWidth = heads * headDim
    let keyEnd = queryWidth + kvHeads * headDim
    let valueEnd = keyEnd + kvHeads * headDim
    let projection = qkvr(input)
    var query = queryNorm(
      projection[.ellipsis, ..<queryWidth].reshaped(batch, length, heads, headDim)
    )
    .swappedAxes(1, sequenceAxis)
    let key = keyConv(projection[.ellipsis, queryWidth..<keyEnd], cache: cache)
    let value = valueConv(projection[.ellipsis, keyEnd..<valueEnd], cache: cache)
    let start = cache.attention.offset
    let (keys, values) = cache.attention.update(
      keys: keyNorm(key.reshaped(batch, length, kvHeads, headDim)).swappedAxes(1, sequenceAxis),
      values: value.reshaped(batch, length, kvHeads, headDim).swappedAxes(1, sequenceAxis))
    let positions = MLXArray.arange(length) + start
    let distance = positions.expandedDimensions(axis: 1) - MLXArray.arange(keys.dim(sequenceAxis))
    var included = distance .>= 0
    if let window { included = logicalAnd(included, distance .< window) }
    let rel = projection[.ellipsis, valueEnd...].reshaped(batch, length, heads, relativeWidth)
    let bias = matmul(rel, relative.asType(input.dtype)).swappedAxes(1, sequenceAxis)
    let index = broadcast(
      clip(distance, min: 0, max: extent - 1), to: [batch, heads, length, keys.dim(sequenceAxis)])
    var positionsBias = which(
      distance .< extent, takeAlong(bias, index, axis: -1), MLXArray(0, dtype: input.dtype))
    if let logFloor {
      let ratio = (positions.asType(.float32) + 1) / Float(logFloor)
      let multiplier = (1 + logAlpha * log(maximum(ratio, MLXArray(1.0))))
        .asType(input.dtype).reshaped(1, 1, length, 1)
      query *= multiplier
      positionsBias *= multiplier
    }
    let mask = which(included, positionsBias, MLXArray(-Float.infinity, dtype: input.dtype))
    let attended = MLXFast.scaledDotProductAttention(
      queries: query,
      keys: keys,
      values: values,
      scale: 1 / Float(headDim),
      mask: .array(mask))
    return output(attended.swappedAxes(1, sequenceAxis).reshaped(batch, length, queryWidth))
  }
}

// MARK: - InklingDenseMLP

private final class InklingDenseMLP: Module, UnaryLayer {
  @ModuleInfo(key: "gate_proj") var gate: Linear
  @ModuleInfo(key: "up_proj") var up: Linear
  @ModuleInfo(key: "down_proj") var down: Linear
  @ParameterInfo(key: "global_scale") var scale: MLXArray

  init(_ config: InklingTextConfiguration) {
    _gate.wrappedValue = Linear(config.hiddenSize, config.mlpWidth, bias: false)
    _up.wrappedValue = Linear(config.hiddenSize, config.mlpWidth, bias: false)
    _down.wrappedValue = Linear(config.mlpWidth, config.hiddenSize, bias: false)
    _scale.wrappedValue = MLXArray.ones([1])
    super.init()
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    down(silu(gate(input)) * up(input)) * scale
  }
}

// MARK: - InklingTextDecoderLayer

private final class InklingTextDecoderLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: InklingDenseAttention
  @ModuleInfo(key: "mlp") var mlp: UnaryLayer
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
  @ModuleInfo(key: "attn_sconv") var attentionConv: InklingTextConvolution
  @ModuleInfo(key: "mlp_sconv") var mlpConv: InklingTextConvolution

  init(_ config: InklingTextConfiguration, sliding: Bool, sparse: InklingSparseGeometry?) {
    _attention.wrappedValue = InklingDenseAttention(config, sliding: sliding)
    if let sparse {
      _mlp.wrappedValue = InklingSparseFFN(sparse)
    } else {
      _mlp.wrappedValue = InklingDenseMLP(config)
    }
    _inputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    _postAttentionNorm.wrappedValue = RMSNorm(
      dimensions: config.hiddenSize, eps: config.epsilon)
    _attentionConv.wrappedValue = InklingTextConvolution(
      channels: config.hiddenSize, kernel: config.kernel, slot: attentionSlot)
    _mlpConv.wrappedValue = InklingTextConvolution(
      channels: config.hiddenSize, kernel: config.kernel, slot: feedForwardSlot)
    super.init()
  }

  func callAsFunction(_ input: MLXArray, cache: InklingDenseLayerCache) -> MLXArray {
    let attended = attention(inputNorm(input), cache: cache)
    let hidden = input + attentionConv(attended, cache: cache)
    return hidden + mlpConv(mlp(postAttentionNorm(hidden)), cache: cache)
  }
}

// MARK: - InklingDenseTrunk

private final class InklingDenseTrunk: Module {
  @ModuleInfo(key: "embed_tokens") var embedding: Embedding
  @ModuleInfo(key: "embed_norm") var embeddingNorm: RMSNorm?
  @ModuleInfo(key: "layers") var layers: [InklingTextDecoderLayer]
  let norm: RMSNorm

  init(_ config: InklingTextConfiguration, sparse: InklingSparseGeometry?) {
    _embedding.wrappedValue = Embedding(
      embeddingCount: config.vocabulary, dimensions: config.hiddenSize)
    if config.normalizeEmbedding {
      _embeddingNorm.wrappedValue = RMSNorm(
        dimensions: config.hiddenSize, eps: config.epsilon)
    }
    _layers.wrappedValue = config.layerTypes.enumerated().map { index, type in
      InklingTextDecoderLayer(
        config,
        sliding: type == "hybrid_sliding",
        sparse: config.mlpLayerTypes[index] == "dense" ? nil : sparse)
    }
    norm = RMSNorm(dimensions: config.hiddenSize, eps: config.epsilon)
    super.init()
  }

  func embed(_ ids: MLXArray) -> MLXArray {
    let values = embedding(ids)
    return embeddingNorm?(values) ?? values
  }

  func callAsFunction(_ embeddings: MLXArray, cache: [InklingDenseLayerCache]) -> MLXArray {
    var hidden = embeddings
    for (layer, state) in zip(layers, cache) { hidden = layer(hidden, cache: state) }
    return norm(hidden)
  }
}

// MARK: - InklingPromptFeatures

struct InklingPromptFeatures {
  let token: Int
  let values: MLXArray
}

// MARK: - InklingTextModel

/// The first-generation Inkling decoder applies a dense or sparse feed-forward
/// module at each layer, according to the checkpoint layout.
final class InklingTextModel: Module {
  @ModuleInfo(key: "model") private var model: InklingDenseTrunk
  @ModuleInfo(key: "lm_head") private var head: Linear?
  private let config: InklingTextConfiguration
  private let sparse: InklingSparseGeometry?

  init(_ config: InklingTextConfiguration) throws {
    try config.validate()
    let geometry = try config.sparseGeometry()
    self.config = config
    self.sparse = geometry
    _model.wrappedValue = InklingDenseTrunk(config, sparse: geometry)
    if !config.tied {
      _head.wrappedValue = Linear(config.hiddenSize, config.vocabulary, bias: false)
    }
    super.init()
  }

  func prepareExpertCheckpoint(
    _ checkpoint: ModelCheckpoint, modelOpt: Bool = false
  ) throws -> ModelCheckpoint {
    guard let sparse else {
      if modelOpt {
        throw ModelFactoryError.invalidConfiguration(
          "ModelOpt NVFP4 Inkling needs routed expert tensors.")
      }
      return checkpoint
    }
    var result = checkpoint
    var packed: [Int] = []
    let firstSparse = config.firstSparseLayer
    for index in config.mlpLayerTypes.indices where config.mlpLayerTypes[index] != "dense" {
      let key = "model.llm.layers.\(index).mlp.experts.w13_weight"
      let dtype = checkpoint.weights[key]?.dtype
      if modelOpt {
        let floating: [DType] = [.float16, .bfloat16, .float32]
        let expected = index == firstSparse ? floating : [.uint8]
        guard let dtype, expected.contains(dtype) else {
          throw ModelFactoryError.invalidConfiguration(
            "Check the ModelOpt NVFP4 Inkling expert precision at \(key).")
        }
      }
      if dtype == .uint8 {
        packed.append(index)
      }
      result = try InklingExpertCheckpoint.remap(
        result, layer: index, shape: sparse, modelOpt: modelOpt)
    }
    guard !modelOpt || !packed.isEmpty else {
      throw ModelFactoryError.invalidConfiguration(
        "ModelOpt NVFP4 Inkling needs packed routed expert tensors.")
    }
    for index in packed {
      guard let module = model.layers[index].mlp as? InklingSparseFFN else {
        throw ModelFactoryError.invalidConfiguration(
          "An Inkling packed expert layer must use sparse routing.")
      }
      try module.usePackedExperts()
    }
    return result
  }

  var loraLayers: [Module] { model.layers }

  func makeCache() -> [InklingDenseLayerCache] {
    (0..<config.layers).map { _ in InklingDenseLayerCache() }
  }

  func callAsFunction(
    _ ids: MLXArray,
    media: [InklingPromptFeatures] = [],
    cache: [InklingDenseLayerCache]? = nil
  ) throws -> MLXArray {
    try forward(embeddings(ids, media: media), cache: cache ?? makeCache())
  }

  func embeddings(_ ids: MLXArray, media: [InklingPromptFeatures]) throws -> MLXArray {
    guard ids.ndim == matrixRank, ids.size > 0, ids.dtype.isInteger else {
      throw VLMError.processing("Provide an Inkling text token matrix.")
    }
    let invalid = logicalOr(ids .< 0, ids .>= config.vocabulary)
    guard !invalid.any().item(Bool.self) else {
      throw VLMError.processing("An Inkling token falls outside the configured vocabulary.")
    }
    var embeddings = model.embed(ids.asType(.int32))
    guard Set(media.map(\.token)).count == media.count else {
      throw VLMError.processing("Inkling media types require distinct placeholder tokens.")
    }
    for feature in media {
      guard ids.dim(0) == 1 else {
        throw VLMError.processing("Prepare one Inkling media prompt at a time.")
      }
      let positions = ids.asArray(Int.self).enumerated().compactMap { index, token in
        token == feature.token ? Int32(index) : nil
      }
      guard !positions.isEmpty, feature.values.shape == [positions.count, config.hiddenSize],
        [.float16, .bfloat16, .float32].contains(feature.values.dtype)
      else {
        throw VLMError.processing(
          "Inkling media embeddings must match the prompt and text width.")
      }
      let slots = broadcast(
        MLXArray(positions, [1, positions.count, 1]),
        to: [1, positions.count, config.hiddenSize])
      embeddings = putAlong(
        embeddings,
        slots,
        values: feature.values.expandedDimensions(axis: 0).asType(embeddings.dtype),
        axis: 1)
    }
    return embeddings
  }

  func forward(_ embeddings: MLXArray, cache: [InklingDenseLayerCache]) throws -> MLXArray {
    let start = cache.first?.attention.offset ?? 0
    guard start >= 0, cache.count == config.layers,
      cache.allSatisfy({ layer in
        layer.attention.offset == start
          && (start == 0 || layer.attention.state.first?.dim(0) == embeddings.dim(0))
      }),
      embeddings.dim(1) <= config.maxPositions - start
    else { throw VLMError.processing("Check the Inkling text cache length and layer count.") }
    let hidden = model(embeddings, cache: cache) / config.logitDivisor
    let logits = head?(hidden) ?? model.embedding.asLinear(hidden)
    return logits[.ellipsis, ..<(config.unpaddedVocabulary ?? config.vocabulary)]
  }
}
