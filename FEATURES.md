# LMD feature inventory

This inventory covers the entire repository and the intended capabilities of the completed native inference plan.

**WIP** marks every feature that has not merged into [main](https://github.com/agoodkind/lmd/tree/main), including locally implemented features and planned work.

The [native inference work tracker](Documentation/Plans/NativeInference.md#work-tracker) lists the five phases, local test results and remaining work.

## 1. Server architecture

| Feature | Status |
|---|---|
| Native macOS inference server | Merged |
| Apple Silicon support through Swift, MLX and Metal | Merged |
| Local HTTP API | Merged |
| Native XPC control interface | Merged |
| Per-user LaunchAgent with automatic startup | Merged |
| Dedicated model host processes | Merged |
| Process isolation between loaded models | Merged |
| Automatic model loading on first request | Merged |
| Concurrent model residency | Merged |
| Automatic cleanup of orphaned model processes | Merged |
| Configurable host, port and resource limits | Merged |
| Typed configuration validation | Merged |
| TOML broker defaults and live updates to idle timeouts and prompt caching | Merged |
| Automatic broker restart after active HTTP and XPC requests finish | Merged |
| Engine readiness and detailed runtime status | **WIP** |
| Graceful shutdown and request draining | **WIP** |
| Idle weight release with automatic restoration of load settings | **WIP** |

## 2. Model management

| Feature | Status |
|---|---|
| LM Studio model directory discovery | Merged |
| Hugging Face cache discovery | Merged |
| Duplicate model detection | Merged |
| Model type and capability detection | Merged |
| Hugging Face model downloads with progress reporting | Merged |
| Local model deletion with confirmation | Merged |
| Manual model loading and unloading | Merged |
| Bulk model unloading | Merged |
| Custom model identifiers and aliases | Merged |
| Model pinning | Merged |
| Configurable idle expiration | Merged |
| Model eviction priorities | Merged |
| Memory estimates before loading | Merged |
| Configurable context length | Merged |
| Hugging Face model search | **WIP** |
| MLX and GGUF format filtering | **WIP** |
| Selective quantization downloads | **WIP** |
| Multi-file GGUF checkpoint discovery and downloads | **WIP** |
| Vision projector discovery and downloads, including model-prefixed GGUF projectors | **WIP** |
| Draft model discovery and downloads | **WIP** |
| Automatic compatible draft selection | **WIP** |
| Per-model inference profiles | **WIP** |
| Profile-specific sampling, reasoning, cache and speculation settings | **WIP** |
| Language-only loading of multimodal models | **WIP** |
| Individual model capability inspection | **WIP** |
| LoRA adapter loading and management | **WIP** |

## 3. Text generation

| Feature | Status |
|---|---|
| Chat completions | Merged |
| Text completions | Merged |
| Streaming and buffered responses | Merged |
| Multi-turn conversations | Merged |
| System, user, assistant and tool messages | Merged |
| Greedy decoding | Merged |
| Optional log probability normalization for greedy decoding | **WIP** |
| Temperature sampling | Merged |
| Top-K, Top-P and Min-P sampling | Merged |
| Repetition penalties | Merged |
| Seeded generation | Merged |
| Stop sequences | Merged |
| Maximum output tokens | Merged |
| Thinking mode | Merged |
| Thinking token budgets | Merged |
| Reasoning content separation | Merged |
| Chat template parameters | Merged |
| JSON object output | Merged |
| Function calling | Merged |
| Automatic, disabled and named tool selection | Merged |
| Frequency and presence penalties | **WIP** |
| Model-specific sampling defaults | **WIP** |
| Reasoning effort levels and aliases | **WIP** |
| Enforced reasoning limits | **WIP** |
| Encrypted reasoning replay | **WIP** |
| End-of-sequence suppression | **WIP** |
| Log probabilities for chosen tokens and ranked alternatives in Chat Completions | **WIP** |
| Exact reasoning and generated token accounting | **WIP** |
| Prompt processing and generation progress events | **WIP** |
| Extended context scaling | **WIP** |
| Model-specific tokenizer and template compatibility | **WIP** |

## 4. Inference acceleration

| Feature | Status |
|---|---|
| GPU inference through Metal | Merged |
| MLX tensor operations | Merged |
| Apple M5 Neural Accelerator matrix multiplication | Merged |
| Ahead-of-time compilation of seven NAX kernels | Merged |
| FP16 and BF16 Metal compiler workaround | Merged |
| MLX allocator reuse and memory controls | Merged |
| Standard speculative decoding for chat and text completions | **WIP** |
| Automatic and explicit local DFlash draft selection for Qwen3.5 | **WIP** |
| DFlash2 speculative decoding | **WIP** |
| Per-request context limits during DFlash verification | **WIP** |
| Multi-token prediction (MTP) | **WIP** |
| Serial and parallel Qwen text MTP with TurboQuant and a native prediction cache | **WIP** |
| Parallel Qwen3.5 text MTP with native, BF16 or INT8 target attention | **WIP** |
| Qwen3.5 MoE MTP with streamed target experts, a resident prediction head and per-request disk snapshots | **WIP** |
| Qwen prediction heads in safetensors checkpoints | **WIP** |
| Gemma 4 and Gemma 4 Unified prediction assistants | **WIP** |
| Target and assistant memory reservations for MTP | **WIP** |
| SpecPrefill sparse prompt processing | **WIP** |
| SpecPrefill targets and scorers for Qwen2, Qwen3, Qwen3.5, Qwen3.8 and Llama text models | **WIP** |
| Automatic draft compatibility validation | **WIP** |
| Batched draft generation and target verification | **WIP** |
| Partial acceptance and cache rollback | **WIP** |
| Continuous batching | **WIP** |
| Qwen2, Qwen3, Qwen3.5 and Qwen3-Next batches with BF16 or INT8 attention | **WIP** |
| Dense Qwen2, Qwen3 and Llama batches with affine or TurboQuant attention | **WIP** |
| Qwen2.5-VL and Qwen3-VL batches with compressed attention and separate media positions | **WIP** |
| Qwen2 targets with affine or TurboQuant attention and native external draft caches | **WIP** |
| Dynamic admission into running batches | **WIP** |
| Concurrent speculative decoding | **WIP** |
| Multi-token prediction for Qwen3.5 vision models in safetensors and GGUF formats | **WIP** |
| Configurable prompt processing chunks | **WIP** |
| Core ML prompt encoder export | **WIP** |
| Core ML prompt processing with MLX generation | **WIP** |
| Core ML prefill for dense Qwen3.5 text models with full attention | **WIP** |
| Opt-in split Core ML prefill for a 256-token prefix with floating-point Qwen2 checkpoints | **WIP** |
| Neural Engine inference | **WIP** |
| Additional M5 attention and quantization optimizations | **WIP** |

## 5. Prompt and KV caching

| Feature | Status |
|---|---|
| In-memory prompt caching | Merged |
| Matching prompt prefix reuse | Merged |
| Configurable prompt cache token limits | Merged |
| Rotating attention caches | Merged |
| Basic 4-bit and 8-bit KV cache controls | Merged |
| Configurable cache entry counts | **WIP** |
| Persistent SSD prompt caching | **WIP** |
| Cache restoration after model unload or restart | **WIP** |
| Shared prefix blocks across conversations | **WIP** |
| Reuse of previous assistant replies | **WIP** |
| Partial cache restoration after prompt edits | **WIP** |
| Recurrent model state checkpoints | **WIP** |
| DFlash2 draft feature caching | **WIP** |
| Image and video prefix caching | **WIP** |
| Cache isolation through `cache_salt` | **WIP** |
| Cache identity based on weights, tokenizer, adapters and inference settings | **WIP** |
| Versioned snapshot validation | **WIP** |
| Disk quotas and automatic eviction | **WIP** |
| Live cache inspection and clearing | **WIP** |
| Disk cache inspection and clearing | **WIP** |
| Cache hit, miss and invalidation diagnostics | **WIP** |
| Active attention storage on SSD for Qwen2, full-attention Qwen3 and Llama | **WIP** |
| BF16 and symmetric INT8 attention caches for Qwen2, Qwen3, Qwen3.5 and Qwen4 MoE | **WIP** |
| Affine 4-bit and 8-bit attention cache defaults and request overrides | **WIP** |
| Qwen4 MoE NVFP4 attention caches for ordinary decoding and DFlash2 | **WIP** |
| TurboQuant at 2, 2.5, 3, 3.5, 4, 6 and 8 bits with `--turbo-kv-bits` | **WIP** |
| FP32 and BF16 active recurrent state | **WIP** |
| Exact and INT8 recurrent disk snapshots for Qwen3.5 and Qwen4 MoE | **WIP** |
| Disk prompt-prefix snapshots for serial and parallel Qwen2 pairs with native, BF16 or INT8 attention | **WIP** |
| Disk prompt-prefix snapshots for serial and parallel Qwen3.5 full-attention text with an embedded MTP head | **WIP** |
| Compressed snapshot persistence and restoration | **WIP** |

## 6. Model formats and quantization

| Feature | Status |
|---|---|
| MLX model checkpoints | Merged |
| Safetensors and sharded model weights | Merged |
| FP32, FP16 and BF16 inference | Merged |
| Native MLX quantized weights | Merged |
| Affine embedding quantization | Merged |
| MXFP8 embedding quantization | Merged |
| NV-Embed weight conversion | Merged |
| Embedding conversion parity testing | Merged |
| FP8 decoding primitives | Merged |
| Native GGUF inference | **WIP** |
| GGUF F32, F16 and BF16 weights | **WIP** |
| GGUF Q4, Q5 and Q8 legacy formats | **WIP** |
| GGUF Q2_K through Q6_K and Q8_K | **WIP** |
| GGUF IQ1, IQ2, IQ3 and IQ4 families | **WIP** |
| GGUF ternary quantization | **WIP** |
| Prism PQ2_0 tensor decoding | **WIP** |
| Folded Hadamard weight transforms | **WIP** |
| Rotated projections and embeddings | **WIP** |
| Mixed affine, MXFP4, MXFP8 and NVFP4 weights | **WIP** |
| Metal-accelerated GGUF decoding | **WIP** |
| Quantized vision projectors | **WIP** |
| GGUF prediction heads | **WIP** |
| Local MLX text model conversion to affine, MXFP4, MXFP8 or NVFP4 weights | **WIP** |
| Quantized checkpoint quality comparisons | **WIP** |
| SSD expert streaming for stacked Qwen4 MoE safetensors | **WIP** |
| Qwen4 MoE DFlash2 with concurrent expert streaming, compressed attention and disk snapshots | **WIP** |
| Candidate trees with streamed Qwen4 MoE experts and a DFlash2 selector | **WIP** |
| Bounded expert cache for Qwen4 and Qwen3.5 MoE GGUF files and split checkpoints | **WIP** |
| SSD expert streaming for stacked Qwen3.5 MoE safetensors and indexed shards | **WIP** |
| Expert read counts, cache hits and evictions | **WIP** |
| On-demand embedding row loading and caching | **WIP** |
| Bounded GGUF input embedding caches and temporary decoding memory estimates | **WIP** |
| LoRA inference and adapter-specific cache isolation | **WIP** |
| Local MLX and PEFT LoRA adapters with content-based revisions | **WIP** |
| Local F32 and F16 GGUF LoRA files for dense Qwen2 | **WIP** |

The merged MLX dependency does not include low-level SSD expert reads, SSD expert prefetching or TurboKV primitives.

## 7. Model architectures

The merged MLX dependency registers **71 text model types, 28 vision model types and 12 embedding model types**. Several registrations represent variants of the same family. Registration establishes loader availability, while individual checkpoints still require inference verification.

### Text models

| Model family | Status |
|---|---|
| Llama | Merged |
| Mistral, Mixtral and Mistral 3 | Merged |
| Phi, Phi-3 and Phi MoE | Merged |
| Gemma 1, 2, 3, 3n and 4 | Merged |
| Qwen2, Qwen3, Qwen3 MoE and Qwen3 Next | Merged |
| Qwen3.5 dense and MoE | Merged |
| Qwen3.8 dense and MoE registrations | Merged |
| Qwen4 experimental text registration | Merged |
| Prism Hadamard Qwen3.5 registration | Merged |
| DeepSeek V2 and V3 | Merged |
| GLM-4, GLM-4 MoE and MoE Lite | Merged |
| MiniMax | Merged |
| MiMo and MiMo V2 Flash | Merged |
| GPT-OSS | Merged |
| Granite and Granite MoE Hybrid | Merged |
| Cohere | Merged |
| StarCoder2 | Merged |
| MiniCPM | Merged |
| OpenELM | Merged |
| InternLM2 | Merged |
| Falcon H1 | Merged |
| BitNet | Merged |
| SmolLM3 | Merged |
| ERNIE 4.5 | Merged |
| LFM2, LFM2 MoE and LFM3 | Merged |
| OLMo2, OLMo3 and OLMoE | Merged |
| Nemotron H, Puzzle and diffusion variants | Merged |
| Jamba and Mamba2 | Merged |
| NanoChat, Nanbeige, Helium and AceReason | Merged |
| Baichuan M1, EXAONE 4 and Apertus | Merged |
| Lille, Mellum, Bailing MoE, AFMoE, Hunyuan and Ricursive | Merged |
| Qwen3.6 checkpoint compatibility | **WIP** |
| Qwen3.8 27B and Flash-Next compatibility | **WIP** |
| Qwen4 MoE, recurrent state and sparse attention | **WIP** |
| Ornith 122B | **WIP** |
| Flint text generation with global and sliding attention | **WIP** |
| First-generation Inkling text, image and audio chat with dense floating-point checkpoints | **WIP** |
| First-generation Inkling ModelOpt NVFP4 expert checkpoints | **WIP** |
| Inkling 2 mixed-precision and fused checkpoint loading | **WIP** |
| Image capability detection for Inkling 2 and Inkling 2 Loop | **WIP** |
| Vision capability detection for Qwen3.5, Ornith and Prism checkpoints | **WIP** |
| Ternary Bonsai 2 and 2.5 | **WIP** |
| DeepSeek V4 text and DeepSeek V4.1 text and image input | **WIP** |
| Kimi K2 text input and tokenizer conversion | **WIP** |
| Kimi K3 and K3.1 text input | **WIP** |
| GLM-5 Next | **WIP** |
| MiniMax M3 | **WIP** |
| Additional Kimi and MiMo V2 variants | **WIP** |

### Vision models

| Model family | Status |
|---|---|
| PaliGemma | Merged |
| Qwen2-VL and Qwen2.5-VL | Merged |
| Qwen3-VL and Qwen3-VL MoE | Merged |
| Qwen3.5 and Qwen3.8 vision registrations | Merged |
| Prism Hadamard vision registration | Merged |
| Gemma 3, Gemma 4 and Diffusion Gemma | Merged |
| Gemma 4 video inference with mixed frame sizes | **WIP** |
| Idefics3 and SmolVLM | Merged |
| FastVLM and LLaVA Qwen2 | Merged |
| Pixtral and Mistral 3 | Merged |
| LFM2-VL and LFM3-VL | Merged |
| GLM-OCR | Merged |
| GLM-OCR image capability detection in the broker catalog | **WIP** |
| Muse Glimmer | Merged |
| Inkling2 and Inkling2 Loop | Merged |
| Granite Docling | Merged |
| Qwen4 multimodal inference | **WIP** |
| Qwen3.8 Flash-Next vision | **WIP** |
| Dense GLM-4V text and single-image conversations | **WIP** |
| DeepSeek-OCR v1 with floating-point weights and one image up to 640 × 640 pixels | **WIP** |
| DOTS-OCR text and still images | **WIP** |
| MiniMax M3 VL | **WIP** |
| DeepStack intermediate vision features | **WIP** |

### Embedding and ranking models

| Model family | Status |
|---|---|
| BERT, RoBERTa and XLM-RoBERTa | Merged |
| DistilBERT and Nomic BERT | Merged |
| Qwen3 Embedding | Merged |
| EmbeddingGemma and Gemma 3 variants | Merged |
| LFM2 embeddings | Merged |
| ColQwen2.5 text and image embeddings | **WIP** |
| SigLIP image embeddings and SigLIP2 text and image embeddings | **WIP** |
| NVIDIA Mistral bidirectional embeddings | Merged |
| NV-EmbedCode | Merged |
| ModernBERT | **WIP** |
| ModernBERT sequence classification | **WIP** |
| XLM-RoBERTa reranking | **WIP** |
| Jina reranking | **WIP** |
| Qwen3 reranking | **WIP** |
| Decision 3.0 text scoring on Qwen3.5 | **WIP** |
| Clef joint text scoring and OpenJev calibrated text scoring | **WIP** |
| Chat decisions with grouped choices and refusal detection | **WIP** |

## 8. Embeddings and scoring

| Feature | Status |
|---|---|
| Single-text embeddings | Merged |
| Batch embeddings | Merged |
| Floating-point vector output | Merged |
| Normalized embedding vectors | Merged |
| Automatic embedding backend selection | Merged |
| Token-budget-aware batching | Merged |
| Configurable batch row limits | Merged |
| Batch slicing | Merged |
| Priority scheduling for small embedding requests | Merged |
| Automatic MLX cache sizing | Merged |
| Embedding concurrency controls | Merged |
| Embedding token usage reporting | Merged |
| Padding-aware attention and pooling | **WIP** |
| Document reranking | **WIP** |
| ColQwen2.5 text and image reranking with MaxSim | **WIP** |
| Top-N ranking results | **WIP** |
| Relevance probability scoring | **WIP** |
| Predicate decisions | **WIP** |
| Multiple-choice decisions | **WIP** |
| Ordered score decisions | **WIP** |
| Model-specific classification heads | **WIP** |
| Decision calibration and refusal handling | **WIP** |

## 9. Images, video, documents and audio

| Feature | Status |
|---|---|
| Multimodal chat with image inputs | Merged |
| Qwen3 Omni Thinker text, still images, sampled video and WAV input | **WIP** |
| Base64 image inputs | Merged |
| Image URL inputs | Merged |
| Local video file inference | Merged |
| Configurable video frame sampling rate | Merged |
| Configurable maximum frame count | Merged |
| Model-specific video capability detection | Merged |
| Video streaming responses | Merged |
| Multiple images and videos with extended model support | **WIP** |
| GGUF vision inference | **WIP** |
| Mixed-precision vision projectors | **WIP** |
| Video prompt and generation timing reports | **WIP** |
| PDF document ingestion | **WIP** |
| Selectable PDF text extraction | **WIP** |
| Scanned PDF page rendering | **WIP** |
| Mixed text and graphics processing | **WIP** |
| Apple Vision OCR | **WIP** |
| Model-based OCR | **WIP** |
| Local speech synthesis | **WIP** |
| Voice enumeration and selection | **WIP** |
| WAV audio generation | **WIP** |
| Audio transcription | **WIP** |
| Incremental transcript events for uploaded audio | **WIP** |
| Realtime transcription with Apple Speech and local Whisper | **WIP** |
| Speaker identification and diarization | **WIP** |
| Overlapping speech recognition | **WIP** |
| Native compatible speech model execution | **WIP** |

## 10. Structured output and tool calling

| Feature | Status |
|---|---|
| Prompt-based JSON enforcement | Merged |
| OpenAI function definitions | Merged |
| Tool call streaming | Merged |
| Tool result messages | Merged |
| Tool selection and filtering | Merged |
| Grammar-constrained JSON generation | **WIP** |
| JSON Schema enforcement | **WIP** |
| Regular expression constraints | **WIP** |
| Fixed-choice generation | **WIP** |
| EBNF grammar constraints | **WIP** |
| Enforced required function calls | **WIP** |
| Schema-typed tool arguments | **WIP** |
| Parallel tool call controls | **WIP** |
| Deferred tool definitions | **WIP** |
| Tool references | **WIP** |
| Custom text and grammar tools | **WIP** |
| Reasoning-aware tool parsing | **WIP** |
| MCP server discovery | **WIP** |
| MCP tool catalog discovery and filtering | **WIP** |
| MCP stdio transport | **WIP** |
| MCP Streamable HTTP transport | **WIP** |
| Authenticated MCP tool execution | **WIP** |
| Required MCP calls with Draft 7 schemas and bounded integer arguments | **WIP** |

## 11. Memory management and scheduling

| Feature | Status |
|---|---|
| System memory reserve | Merged |
| Memory pressure monitoring | Merged |
| Admission checks before model loading | Merged |
| Concurrent load memory reservations | Merged |
| Idle model eviction | Merged |
| Priority-based model eviction | Merged |
| Busy model draining and preemption | Merged |
| Reload cooldowns | Merged |
| Concurrent request queues | Merged |
| Queue timeouts | Merged |
| Model process memory measurement | Merged |
| MLX active and peak memory measurement | Merged |
| Architecture-aware memory estimation | **WIP** |
| KV cache and workspace estimation | **WIP** |
| Temporary dequantization buffer estimation | **WIP** |
| Vision encoder and projector memory estimation | **WIP** |
| Draft model and speculative verification memory estimation | **WIP** |
| Retained prompt snapshot accounting | **WIP** |
| Historical peak-based reservation adjustments | **WIP** |
| Per-model memory reclamation thresholds | **WIP** |
| Foreground, normal and background request priorities | **WIP** |
| Prompt and generation suspension and resumption | **WIP** |
| Memory reservations for suspended requests | **WIP** |
| Preservation of sampling and attention state during suspension | **WIP** |
| Priority promotion after ten seconds without progress | **WIP** |
| Request deadlines | **WIP** |
| Cancellation during loading, prefill, generation and suspension | **WIP** |
| Per-request phase, progress and cache policy inspection | **WIP** |

## 12. Power and thermal management

| Feature | Status |
|---|---|
| Battery charge monitoring | Merged |
| AC power detection | Merged |
| Low Power Mode detection | Merged |
| High Power Mode override | Merged |
| Automatic embedding throttling on battery | Merged |
| Automatic inference suspension at low battery | Merged |
| Automatic inference resumption after charging | Merged |
| CPU and GPU temperature monitoring | Merged |
| CPU and GPU utilization monitoring | Merged |
| CPU, GPU, Neural Engine and system power measurements | Merged |
| Battery discharge measurements | Merged |
| RAM, swap and virtual memory monitoring | Merged |
| Time-series sensor recording | Merged |
| Benchmark-specific fan coordination through the SMC helper | Merged |
| Configurable benchmark fan priorities, temperature curves and activity thresholds | Merged |
| Per-engine power and thermal performance comparisons | **WIP** |

The regular `lmd-serve` broker currently disables fan control. The standalone benchmark harness has its own fan coordinator.

## 13. Distributed inference

| Feature | Status |
|---|---|
| Local multi-process inference workers | **WIP** |
| SSH worker transport | **WIP** |
| TCP Ring transport | **WIP** |
| Distributed collective operations | **WIP** |
| Bonjour worker discovery | **WIP** |
| Worker memory budget discovery | **WIP** |
| Checkpoint weight inventory | **WIP** |
| Layer partition planning | **WIP** |
| Unequal worker memory budgets | **WIP** |
| Distributed Llama inference | **WIP** |
| Distributed Qwen2 inference with query, key and value biases | **WIP** |
| Distributed dense Qwen3 inference with full attention | **WIP** |
| Distributed dense Qwen3.5 text inference with recurrent and full attention layers | **WIP** |
| Quantized distributed inference | **WIP** |
| Distributed prompt processing with local decoding | **WIP** |
| Attention cache and recurrent state transfer | **WIP** |
| Checkpoint integrity validation | **WIP** |
| Persistent workers across token batches | **WIP** |
| Shared prompt prefixes on every rank | **WIP** |
| Concurrent pipeline execution over local and SSH connections | **WIP** |
| Layer rebalancing from individual or batched decode timings | **WIP** |
| Worker failure and cancellation handling | **WIP** |
| Worker computation, JSON processing, TCP Ring transfers and placement timing | **WIP** |
| Broker-managed distributed execution over XPC with admission, cancellation and recovery | **WIP** |

## 14. HTTP API inventory

The merged broker registers 14 HTTP method and path combinations. The inference worktree adds 28 HTTP combinations and a WebSocket endpoint for live transcription.

### OpenAI and Anthropic APIs

| Method | Endpoint | Status |
|---|---|---|
| GET | `/v1/models` | Merged |
| GET | `/v1/models/{id}` | **WIP** |
| POST | `/v1/chat/completions` | Merged |
| POST | `/v1/completions` | Merged |
| POST | `/v1/embeddings` | Merged |
| POST | `/v1/responses` | **WIP** |
| GET | `/v1/responses/{id}` | **WIP** |
| DELETE | `/v1/responses/{id}` | **WIP** |
| POST | `/v1/messages` | **WIP** |
| POST | `/v1/messages/count_tokens` | **WIP** |
| POST | `/v1/chat/completions/count_tokens` | **WIP** |
| POST | `/v1/tokenize` | **WIP** |
| POST | `/v1/detokenize` | **WIP** |
| POST | `/tokenize` | **WIP** |
| POST | `/detokenize` | **WIP** |
| POST | `/apply-template` | **WIP** |

### Specialized inference APIs

| Method | Endpoint | Status |
|---|---|---|
| POST | `/v1/rerank` | **WIP** |
| POST | `/v1/decisions` | **WIP** |
| POST | `/v1/judgments` | **WIP** |
| POST | `/v1/systemone` | **WIP** |
| GET | `/v1/audio/voices` | **WIP** |
| POST | `/v1/audio/speech` | **WIP** |
| POST | `/v1/audio/transcriptions` | **WIP** |
| GET | `/v1/audio/transcriptions/realtime` (WebSocket) | **WIP** |
| GET | `/v1/mcp/servers` | **WIP** |
| GET | `/v1/mcp/tools` | **WIP** |
| POST | `/v1/mcp/execute` | **WIP** |

### Management and monitoring APIs

| Method | Endpoint | Status |
|---|---|---|
| GET | `/health` | Merged |
| GET | `/ready` | **WIP** |
| GET | `/status` | **WIP** |
| GET | `/metrics` | Merged |
| GET | `/swiftlmd/loaded` | Merged |
| GET | `/swiftlmd/metrics` | Merged |
| GET | `/swiftlmd/traces` | Merged |
| GET | `/swiftlmd/events` | Merged |
| GET | `/swiftlmd/usage` | **WIP** |
| GET | `/swiftlmd/prompt-cache` | **WIP** |
| DELETE | `/swiftlmd/prompt-cache` | **WIP** |
| POST | `/swiftlmd/preload` | Merged |
| POST | `/swiftlmd/unload` | Merged |
| POST | `/api/v1/models/load` | Merged |
| POST | `/api/v1/models/unload` | Merged |
| POST | `/v1/memory/release` | **WIP** |

## 15. Command-line interface

| Command | Capability | Status |
|---|---|---|
| `lmd serve` | Run the broker | Merged |
| `lmd ls` | List local models | Merged |
| `lmd status` | Inspect loaded models and memory | Merged |
| `lmd load` | Load or estimate a model | Merged |
| `lmd load --adapter` | Apply a local LoRA adapter during loading | **WIP** |
| `lmd load --preemption` | Allow higher-priority requests to interrupt prompt processing and generation | **WIP** |
| `lmd load --spec-prefill` | Select long prompt chunks with a separate scoring model | **WIP** |
| `lmd load --stream-experts` | Read selected Qwen4 expert weights from SSD | **WIP** |
| `lmd unload` | Unload models | Merged |
| `lmd pull` | Download models | Merged |
| `lmd quantize` | Convert and reload a local text checkpoint | **WIP** |
| `lmd rm` | Delete local models | Merged |
| `lmd embed` | Generate embeddings | Merged |
| `lmd tui` | Open the terminal interface | Merged |
| `lmd bench` | Run the benchmark harness | Merged |
| `lmd bench run` | Run a benchmark configuration | Merged |
| `lmd bench run --measure-device` | Sample host activity during benchmark trials | **WIP** |
| `lmd bench embed` | Benchmark embeddings | Merged |
| `lmd qa` | Exercise the terminal interface | Merged |
| `lmd qa inference` | Verify reduced model checkpoints with an isolated broker | **WIP** |
| `lmd search` | Search Hugging Face | **WIP** |
| `lmd profile save` | Create or replace a profile | **WIP** |
| `lmd profile list` | List profiles | **WIP** |
| `lmd profile show` | Inspect profile settings | **WIP** |
| `lmd profile delete` | Delete a profile | **WIP** |
| `lmd cache list` | Inspect persistent caches | **WIP** |
| `lmd cache live` | Inspect a resident model's cache | **WIP** |
| `lmd cache clear` | Delete cached snapshots | **WIP** |
| `lmd export-prefill` | Compile a Core ML prompt encoder | **WIP** |
| `lmd cluster advertise` | Advertise a worker | **WIP** |
| `lmd cluster peers` | Discover workers | **WIP** |
| `lmd cluster inventory` | Inspect checkpoint weights | **WIP** |
| `lmd cluster plan` | Calculate layer assignments | **WIP** |
| `lmd cluster infer` | Run partitioned inference | **WIP** |
| `lmd load --cluster` | Load partitioned workers under the broker | **WIP** |
| `lmd cluster generate` | Generate token batches with a loaded cluster | **WIP** |
| `lmd cluster infer --ring` | Exchange activation tensors between local workers over TCP | **WIP** |
| `lmd cluster worker` | Run an inference worker | **WIP** |
| `lmd cluster ring` | Verify TCP Ring collectives | **WIP** |

## 16. Terminal interface

| Feature | Status |
|---|---|
| Interactive terminal interface | Merged |
| Monitor tab | Merged |
| Model library tab | Merged |
| Benchmark tab | Merged |
| Events tab | Merged |
| Performance metrics tab | Merged |
| Keyboard navigation | Merged |
| Mouse navigation and scrolling | Merged |
| Terminal resizing | Merged |
| Model search and filtering | Merged |
| Model sorting | Merged |
| Model loading and unloading | Merged |
| Live broker event display | Merged |
| GPU allocation and cache details per model | **WIP** |
| Model loading and inference peak memory display | **WIP** |
| Draft model and speculation details | **WIP** |
| Cache precision and prompt processing settings | **WIP** |

## 17. Monitoring and observability

| Feature | Status |
|---|---|
| Structured macOS unified logging | Merged |
| Instruments performance signposts | Merged |
| Request IDs and cross-process correlation | Merged |
| Per-phase inference tracing | Merged |
| In-memory trace history | Merged |
| Broker and model host metrics aggregation | Merged |
| Prometheus metrics endpoint | Merged |
| OpenTelemetry metrics export | Merged |
| OpenTelemetry trace export | Merged |
| Grafana dashboard definition | Merged |
| Server-Sent Events for broker lifecycle changes | Merged |
| Model loading and eviction events | Merged |
| Embedding queue and batch metrics | Merged |
| GPU allocation tracking | Merged |
| Persistent hourly usage accounting | **WIP** |
| Per-model token usage reports | **WIP** |
| Cached token accounting | **WIP** |
| Usage accounting when clients disable usage events | **WIP** |
| Reasoning token accounting | **WIP** |
| Draft proposal and acceptance metrics | **WIP** |
| Prompt cache storage and reuse metrics | **WIP** |
| Active request age, phase and priority | **WIP** |
| Memory release and restoration metrics | **WIP** |
| Host disk read and write rates | **WIP** |
| Per-model SSD reads and writes | **WIP** |

## 18. Benchmarking

| Feature | Status |
|---|---|
| Multi-model benchmark runs | Merged |
| JSON and TOML benchmark configurations | Merged |
| Prompt file selection | Merged |
| Repository content as benchmark input | Merged |
| Per-model context and output limits | Merged |
| Thinking and non-thinking variants | Merged |
| Per-request timeouts | Merged |
| Saved JSON results | Merged |
| Skip previously completed benchmark cases | Merged |
| Synthetic embedding workloads | Merged |
| Custom embedding corpora | Merged |
| Seeded embedding benchmarks | Merged |
| Median and 95th percentile embedding latency | Merged |
| Thermal and memory sampling during benchmarks | Merged |
| Concurrent chat benchmark execution | **WIP** |
| Cold prompt cache trials that require zero cached tokens | **WIP** |
| Warmup and measured batches for each prompt | **WIP** |
| Median and 95th percentile chat latency | **WIP** |
| Sampling controls and recorded model load settings | **WIP** |
| Time-weighted host power, temperature, memory and disk activity | **WIP** |
| Standalone oMLX comparisons | **WIP** |
| Standalone Splash comparisons | **WIP** |
| Model initialization and loading measurements | **WIP** |
| Time to first token | **WIP** |
| Prompt processing throughput | **WIP** |
| Generation throughput and token intervals | **WIP** |
| Aggregate concurrent throughput | **WIP** |
| Fixed-length generation tests | **WIP** |
| Draft acceptance, generation, verification and rollback measurements | **WIP** |
| Cold, RAM, SSD and partial cache comparisons | **WIP** |
| Long-context tests through 128K tokens | **WIP** |
| Sustained 30-minute load tests | **WIP** |
| CPU, GPU and Neural Engine comparisons | **WIP** |
| Distributed execution performance comparisons | **WIP** |

## 19. Client compatibility

| Client or protocol | Status |
|---|---|
| OpenAI Chat Completions clients | Merged |
| OpenAI Completions clients | Merged |
| OpenAI Embeddings clients | Merged |
| LM Studio-style model load and unload requests | Merged |
| OpenAI Responses clients | **WIP** |
| Least recently used eviction after response retrieval or continuation | **WIP** |
| Consecutive developer instructions in OpenAI Responses requests | **WIP** |
| Anthropic Messages clients | **WIP** |
| Anthropic redacted thinking and Claude Code billing headers in replayed messages | **WIP** |
| Claude Code | **WIP** |
| Codex | **WIP** |
| OpenCode | **WIP** |
| MCP clients and external tool servers | **WIP** |
| OpenAI-compatible speech clients | **WIP** |
| Reranking and decision clients | **WIP** |

## 20. Build, testing and distribution

| Feature | Status |
|---|---|
| Swift Package Manager builds | Merged |
| Tuist and Xcode Metal compilation | Merged |
| Shared Swift build tooling | Merged |
| Pinned upstream dependency archives | Merged |
| SHA-256 archive integrity verification | Merged |
| Ordered downstream dependency patches | Merged |
| Intermediate source tree verification | Merged |
| Incremental dependency preparation | Merged |
| Incremental compilation | Merged |
| SwiftLM binary caching | Merged |
| Metal library caching | Merged |
| NAX kernel caching | Merged |
| Metal and NAX cache reuse after SwiftLM and MLX Swift LM changes | **WIP** |
| Compiler and build-setting cache invalidation | Merged |
| Dependency regression protection tests | Merged |
| SwiftLint, Swift formatting and complexity checks | Merged |
| Periphery dead-code analysis | Merged |
| SwiftCheck source rules | Merged |
| Dependency vulnerability scanning | Merged |
| Unit and integration testing | Merged |
| HTTP and video smoke tests | Merged |
| Isolated test broker | Merged |
| Terminal snapshot tests | Merged |
| tmux, PTY and iTerm QA drivers | Merged |
| GitHub Actions CI | Merged |
| Independent archive reconstruction workflow | Merged |
| Fork comparison workflow | Merged |
| Dependency version and upstream synchronization tooling | Merged |
| Dependabot automation | Merged |
| Renovate configuration | Merged |
| Developer ID code signing | Merged |
| Apple notarization | Merged |
| Automated stable and prerelease packaging | Merged |
| GitHub release publication | Merged |
| LaunchAgent installation, restart and removal | Merged |
| Homebrew formula template | Merged |
| Complete native inference regression matrix | **WIP** |
| Compare trained embedding models with full-precision reference vectors | **WIP** |
| Cross-engine correctness and performance verification | **WIP** |

## Hardware testing

| Capability | Status |
|---|---|
| NVIDIA CUDA execution | **No hardware to test** |
| Physical multi-Mac verification | **No hardware to test** |
| Thunderbolt RDMA and JACCL | **No hardware to test** |
| Dual Neural Engine execution | **No hardware to test** |

## Scope exclusions

The completed inference plan excludes these capabilities.

- Upstream dashboard and menu bar applications.
- Upstream administration API compatibility.
- External web search services.
- Automatic coding assistant installation and configuration.
- Replication of upstream configuration formats.

## Inventory sources

I compared the merged repository, local inference implementation, pinned dependency source archives and full implementation objective.

- [Merged LMD repository](https://github.com/agoodkind/lmd)
- [Merged broker implementation](Sources/lmd-serve/SwiftLMD.swift)
- [Merged dependency manifest](patches/manifest.json)

**WIP indicates merge status.**
Some WIP capabilities already pass local inference tests, while others still require implementation.
