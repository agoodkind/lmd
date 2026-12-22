# Native inference coverage

LMD implements inference in Swift and Metal. The comparison covers [oMLX 0.8.6rc1](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) and [Splash 1.8.0](https://github.com/incoai/splash/releases/tag/1.8.0). LMD exposes controls through its CLI, TUI, HTTP API and XPC. The scope excludes dashboards and websites.

## Work tracker

The patch review uses `agoodkind/lmd-patch-audit` from the merge of #167. The review excludes new voice and distributed inference features.

| Phase | Status | Evidence and remaining work |
| --- | --- | --- |
| 0. Reconcile branches | Complete | [Pull request #165](https://github.com/agoodkind/lmd/pull/165) merged the eight original pull requests, the SwiftLM changes and the trained embedding checks into `main`. |
| 1. Implement and test with small models | Release passed | All seven in-scope [inference suites](InferenceQA.md) passed with isolated brokers. They cover lifecycle, architectures, draft decoding, embeddings, expert streaming, media and multi-token prediction. The Release broker matched the D1 reference scores. GLM-4.5V counted two prompt tokens for text and eight with an image. |
| 2. Verify trained models | Paused after the first check | All three embedding models exceeded the difference limit against the full-precision reference. EmbeddingGemma also returned different vectors for the same text in a batch and alone. Diagnose both differences before continuing with reranking and the remaining model groups. |
| 3. Measure and improve speed | Full comparison pending | Compare LMD with oMLX and Splash. Measure time to first text for an 8K prompt and throughput with eight concurrent 128K prompts. |
| 4. Verify and prepare for review | In progress | All 34 patch checksums match. LMD calls all 18 added SwiftLM options. The model library passed 290 selected checks at default precision. |

### Dependency changes

| Area | Current state |
| --- | --- |
| Model support | LMD registers Flint, Kimi K2, Kimi K3 and K3.1. LMD implements MiniMax M3 text and vision processing. LMD also implements ColQwen2.5 retrieval, SigLIP and Qwen2 code embeddings, and ModernBERT encoding and reranking. |
| Attention | DeepSeek V4, DeepSeek V4.1, Kimi K3 and GLM-5 Next use one implementation for per-head projections. Dense, 4-bit and 8-bit projections matched the prior implementation bit for bit in 39 CPU and 39 GPU comparisons. |
| Vision | LMD registers DeepSeek V4.1 and GLM-5 Next for text and vision. GLM-4V and GLM-4.5V share the library's image encoder. LMD prepares their prompts and loads their weights. LMD implements DOTS, both DeepSeek OCR versions and Unlimited OCR. LMD builds the shared DeepSeek OCR decoder with attention and expert layers from the library. |
| Inkling | LMD registers both first-generation models and checks their weights and media tokens. LMD also converts Inkling 2 weights. The library exposes the decoder's embeddings and scores for draft verification. |
| Qwen4 | LMD registers the vision model and processor. [LMDWeights](../../Packages/LMDWeights/) builds the decoder layers, computes attention and chooses experts. The library supplies the expert operations and updates each request's cache. |
| Expert streaming | LMD validates MiMo layer dimensions and expert routing. The resident and streamed loaders share weight packing checks. The server and the generation loop check the same reader for errors. |
| GGUF | [LMDGGUF](../../Packages/LMDGGUF/) maps files, validates tensor layouts and selects vision projectors. LMD loads the weights, prepares prediction layers and manages the embedding row cache. The loader compiles with the model library to access internal layer constructors. |
| Adapter loading | LMD validates GGUF and safetensors adapters against the target model before loading weights. The model library provides projection shapes. |
| Prompt selection and memory | LMD selects prompt tokens and stores attention data on disk. It registers its BF16, INT8 and NVFP4 cache types with the model library. LMD validates TurboQuant snapshots before restoring them. The library selects the attention kernel and restores recurrent state after a rejected draft. |
| Serving | LMD validates generation settings, applies sampling penalties and prepares compressed prompts. It implements multi-token prediction, Core ML prefill, draft configuration, prompt lookup, tokenization and stream monitoring. |
| Scoring | LMD uses the library's D1 and D1 Omni loaders. For LFM3 models, LMD groups questions and scores the answers with the library's decoder. SwiftLM handles HTTP requests and concurrency. |
| Prompt storage | LMD selects the reusable prefix, restores the model state and saves the reply after generation finishes. SwiftLM supplies the live request and model. After a restart, builds `d6ded234` and `cf23853a` each read a snapshot from the other version and reproduced the original reply. |
| Server integration | SwiftLM announces readiness after the HTTP socket opens. LMD validates chat and text settings, selects a batcher and monitors response streams. |
| Source layout | LMD groups [server extensions](../../Packages/Inference/) and [model extensions](../../Packages/LMDModels/Sources/) by feature. The build links each group to the compilation target that defines the required internal types. |

### Patch counts and maintenance

The comparison counts patch files and added production Swift lines separately. Each line count compares the final source tree with its upstream revision. It excludes tests, examples, benchmarks and package manifests.

| Dependency | Patch files at `32f74cab` | Current files | Added lines at `32f74cab` | Current added lines |
| --- | ---: | ---: | ---: | ---: |
| SwiftLM | 201 | 9 | 11,070 | 1,675 |
| mlx-swift-lm | 237 | 19 | 32,171 | 3,069 |
| mlx-swift | 9 | 3 | 52 | 52 |
| mlx-audio-swift | 13 | 3 | 922 | 900 |

All 34 patches explain why LMD needs the change. Each links to related upstream issues. Both build patches retain their dependency update banners.

Compared with [the merge of #167](https://github.com/agoodkind/lmd/pull/167), the patches add 3,727 fewer production Swift lines. The Metal backend also adds nine fewer C++ lines. LMD's production sources grew by 6,101 lines after deletions. The table separates code that needs internal APIs from code that compiles in LMD's own targets.

| Compilation targets | Net Swift lines since #167 | Net Swift lines since [e95715eb](https://github.com/agoodkind/lmd/commit/e95715eb38b2c70f9de6214cf8d9d4d9587c7987) |
| --- | ---: | ---: |
| Model library | 2,742 | 2,742 |
| SwiftLM and DFlash | 2,532 | 943 |
| LMD | 827 | 368 |
| Total | 6,101 | 4,053 |

### Section 12 review

SwiftPM evaluated all ten distinct package manifests. The final manifests matched the files that the build prepared. Periphery indexed all 36 LMD extensions that compile in the model library.

LMD runs the GGUF exporter and the Gemma video geometry tests in its backend test suite. The exporter matched the previous checkpoint on all 31 metadata fields, all 54 tensors and all four reference values. Both the resident and streamed GGUF models produced the six expected tokens. Each model proposed three draft tokens and accepted one.

| Scope | What changed |
| --- | --- |
| Server | LMD prepares requests, selects batchers and manages reusable prompts. SwiftLM reports readiness after binding its socket. The HTTP tests wait for that event and check the health endpoint. |
| Generation | LMD verifies draft tokens. The serial and batched DFlash generators report the terminal token to the response handler. The server excludes that token from completion and reasoning counts. |
| Model loading | LMD uses the library's GLM configuration decoder. The decoded values matched the previous implementation in five OCR and vision configurations. |
| Speech | Whisper keeps the segment callback that LMD uses. Kitten tests call the text API with a substitute pronunciation processor. Kokoro validates all weights on every local load. |
| Test coverage | The manifest selects both prompt cancellation suites and the DFlash stop tests. All 46 selected SwiftLM tests passed without skips. LMD checks video timestamps, frame dimensions and the effect of padding on model scores. |

The [D1 Omni tests](https://github.com/ml-explore/mlx-swift-lm/blob/cfab85b1f0da40e34e3408118e1141d0f4db5f30/Tests/MLXLMTests/D1OmniTests.swift#L1085-L1116) compare scores with and without a shared prefix. Both versions failed the same two comparisons on the M5 at default GPU precision. The long prompt produced a maximum score difference of 0.0064911842 in each version. The test allows 0.00084539916. The full precision test changed only the test process's matrix multiplication setting. See the upstream report on [TF32 differences in prefill tests](https://github.com/ml-explore/mlx-swift-lm/issues/357).

| D1 Omni suite | Tests passing at default precision | Tests passing at full float32 precision |
| --- | ---: | ---: |
| Unmodified model library | 34 of 36 | 36 of 36 |
| LMD build | 35 of 37 | 37 of 37 |

### Retained patches

The SwiftLM build patch gives LMD access to the server's request and draft types. The model library build patch compiles LMD's extensions with the library's internal layers. Both packages use the same local MLX build.

| Dependency | Patch | Why LMD needs the change |
| --- | --- | --- |
| SwiftLM | 0001 | The inference engine and calibrator read the library's three fields for each generated token. |
| SwiftLM | 0002 | The architecture probe chooses the loader before a request starts. |
| SwiftLM | 0003 | DFlash controls when to verify tokens, stop a block and restore model state after rejection. |
| SwiftLM | 0004 | The executable parses command options, binds the socket and gives LMD access to the live request and model. |
| SwiftLM | 0005 through 0008 | These tests need the server's internal prefill, prompt cache, batching and draft handlers. The [integration workflow](../../.github/workflows/lmd_integration.yml) runs both SwiftLM test bundles. |
| mlx-swift | 0001 | MLX manages allocation, selects Metal kernels and releases compiled functions. |
| mlx-swift | 0002 | The module update must find the first replacement when quantization skips earlier layers. |
| mlx-swift | 0003 | The Swift package needs C bindings and Metal kernels for the pinned MLX revision. |
| mlx-audio-swift | 0001 | Whisper loads a local tokenizer and checks cancellation between transcript segments. |
| mlx-audio-swift | 0002 | The synthesizer validates local weights and limits frames before allocating memory. |
| mlx-audio-swift | 0003 | The Granite decoder checks the vocabulary and reports the padded frame count to the model host. |

The model library still needs the following changes for features that use internal model state.

| Model library patch | Added lines at `88de00d1` | Current added lines | Why LMD needs the change |
| --- | ---: | ---: | --- |
| 0001 Model loading | 248 | 248 | The model factory selects weight files, creates internal model layers and calls LMD's loaders. |
| 0002 Guided generation | 222 | 222 | The library checks the grammar between model evaluation and token selection. |
| 0003 Model adapters | 107 | 110 | Draft verification reads decoder outputs. DeepSeek OCR needs the internal Llama attention layer. |
| 0004 Selective prefill | 74 | 15 | The library supplies a schedule that LMD can resume between prompt chunks. |
| 0005 Draft verification | 178 | 178 | The draft model resumes at the target model's last saved token. |
| 0006 Attention cache | 553 | 298 | The library creates the cache layers. It must restore recurrent state after a rejected draft. |
| 0007 Expert streaming | 485 | 100 | MiMo selects experts inside the model. LMD supplies the requested weights and reports failed reads. |
| 0008 Embedding and ranking | 307 | 263 | LMD calls Jina scoring with the library's document limit. The embedding encoder needs access to LFM2 layers. |
| 0009 Decisions | 218 | 164 | The LFM3 decision model needs the internal text decoder and image features. |
| 0010 Document recognition | 398 | 156 | The OCR decoder uses the internal DeepSeek expert constructor and GLM image encoder. |
| 0011 Gemma video | 192 | 65 | Gemma's private encoder crops padding from frames and projects the final token's scores. |
| 0012 DeepSeek | 90 | 18 | The library selects the V4.1 parser and returns every tool call in a response frame. |
| 0013 GLM | 61 | 61 | GLM models need access to expert constructors and the video frame budget. |
| 0014 Inkling | 133 | 133 | Inkling 2 supplies embeddings and scores during draft verification. |
| 0015 Qwen3 Omni | 19 | 19 | The library exposes the Qwen decoder and aligns audio with other inputs. |
| 0016 Qwen4 | 515 | 119 | The decoder installs expert layers and restores cache state for rejected drafts. |
| 0017 Qwen vision and recurrence | 715 | 598 | Drafts need intermediate decoder outputs and recurrent state. Kimi and GLM need the internal decay calculation. The count includes 138 unchanged lines for distributed inference. |
| 0018 Generation | 531 | 302 | The token loop controls sampling, cancellation and cache updates. |
| GGUF checkpoint patch | 546 | 0 | LMD supplies the checkpoint loader, test exporter and GGML license. |
| Total | 5,592 | 3,069 | The model library needs 18 feature patches and one build patch. |

LMD registers Qwen3 Omni at server startup and when the standalone engine inspects a local checkpoint. Inkling and Qwen3 Omni share the library's Qwen2 message formatter. The registry comparison counts only models that the library registers itself.

LMD schedules prompt chunks and guided generation. It checks the video token budget before rendering frames and computes image positions for each request in a batch. During draft verification, LMD combines Qwen4 cache rows and saves the outputs of the requested layers.

The shared audio filter reproduced all 190,528 original values bit for bit. The comparison covered both rounding rules with 80 and 128 frequency bands at transform sizes of 400 and 512.

### Checks for the merge of #166

The CPU and GPU checks compared small models with the implementations at `bbb49fb9`. Each check reproduced the earlier result.

| What the comparison checked | CPU matches | GPU matches |
| --- | ---: | ---: |
| D1 question groups, image inputs and scores | 54 | 54 |
| Attention output, stored values, restoration and rollback | 674 | 674 |
| GLM weights and scores with the same random seed | 133 | 133 |
| GLM weights and scores after loading the same checkpoints | 133 | 133 |

All 197 selected model library tests reported the same outcomes at `bbb49fb9` and `98f92a7d`. Each run passed 192 tests, skipped two and failed three. Two D1 Omni tests compared scores with and without a shared prompt prefix. One LFM3 test required an exact match between the saved state and a separate calculation. With a fixed order for generating test weights, both revisions reported identical values for all 20 failed comparisons.

In a separate GPU check, full 32-bit precision resolved both D1 Omni failures. The largest LFM3 difference fell from 0.00091 to 0.00000018. LMD still uses the default precision.

Before replacing the Qwen4 layers, we compared the original and new implementations on the same inputs. All 264 CPU records and 264 GPU records matched byte for byte. The comparison covered checkpoint conversion, prompt processing, multimodal embeddings, decoding and rollback. The GGUF kernels matched all 21 GPU comparisons across Q4_K, Q5_K and Q6_K blocks.

SwiftLM still needs edits for request state, cache restoration and draft generation. The model library still needs internal access for checkpoint loading, attention kernels, hidden states and cache layouts. MiniMax uses its helpers for image patches, SwiGLU and prompt preparation. Upstream ModernBERT lacks support for explicit token positions and ReLU.

The expert loader reads DeepSeek V4 configuration before asking the LMD registry to construct the model. The streaming test confirmed that the model reads experts on demand. A subsequent load kept all experts in memory and produced matching scores.

The trained embedding checks require an explicit suite selection and a checkpoint manifest. The measurements below apply only to the revisions that produced them.

## Archive migration

The integration uses [LMD 81f7358](https://github.com/agoodkind/lmd/commit/81f7358a84a38d0b43d8b9d645a8ada6e503d28f). The [archive manifest](../../patches/manifest.json) selects every dependency and records the checksums for the source archives and patches. A clean export of `df19e75` verified all 194 patches against the cached archives and reproduced the source and test trees in 11.27 seconds. Make skipped preparation in 0.02 seconds on the next run. The cleanup step could not remove a hidden Finder file in a temporary directory. Separate corruption tests rejected a modified SwiftLM archive and a modified DFlash patch.

### SwiftLM integration

[SwiftLM 5730e60](https://github.com/SharpAI/SwiftLM/commit/5730e605a6bd798907aa3c5066f5ac31eeecd2bb) supplies tool schema forwarding, tool message names, DFlash prefetch sizing and parsing for templates that open a thinking block. LMD uses the upstream parser for cached replies, recurrent prefixes, speculative decoding and prediction heads. The serving patch preserves token counts and chosen token probabilities when the parser buffers text. MLX Swift LM exposes the cache layers that the iterator selects after TurboQuant compression.

The preparation script checked each intermediate source tree. Removing a generated package manifest triggered a rebuild that reproduced the same file byte for byte.

SwiftLM passed 560 selected tests with patches through `0073` and MLX Swift LM patches through `0072`. The tests covered tool arguments and selection, reasoning, cache restoration and speculative decoding. The Qwen3.5 draft retained every committed key and value across two appends at both 1,536 and 2,048 tokens. Canceling during the last prompt chunk stopped generation before vocabulary projection or usage reporting. Standard drafts and DFlash reported accepted tokens through the last consumed text fragment when a stop string interrupted a verification round. A tool call separated the stop checks for the preceding and following text. With patch `0072`, MLX Swift LM passed 28 XCTest cases and 112 Swift Testing cases. Coverage included the trained 8-bit Qwen3.5 prefill check, dense and mixture-of-experts GGUF image input, projection precision, recurrent rollback and sampled verification.

MLX Swift LM patch `0068` exposes individual Qwen3.5 layers and uses MLX operations on CPU for layouts that require a custom Metal kernel on GPU. Thirteen tests passed for gated delta computation, convolution, prompt replay, weight conversion and partitioned decoding.

At `df19e75`, LMD passed 964 unit tests and skipped 12 tests. Ten of the skipped tests passed separately against an isolated `Interactive` launchd broker. They covered HTTP, XPC, embedding batches, parallel chat, disk restoration, PDF recognition and model downloads. The large-model restriction defers two BF16 diagnostics that load a 14 GB embedding checkpoint.

[MLX 0.33](https://github.com/ml-explore/mlx/commit/e9ad52966ef065e11da2574b5895c614915d1354) fixes the gated delta chunk choice across different prompt lengths. LMD adapts two C calls and regenerates the Metal and CPU sources. Combining Qwen3.5 projections changed the output width from 6,144 and 2,048 columns to 8,224 after adding two gates. Metal selected a different multiplication kernel. The trained 8-bit model changed token 57 in a 64-token reply. With fusion limited to single rows, all 64 tokens matched in the warmup and four alternating pairs. The text and vision regressions also matched each projection bit for bit at one and 128 rows.

The Debug build took 585.63 seconds with the updated catalog at `df19e75`. SwiftLM Release compilation took 193.99 seconds. Make reused the CMake Metal library and all seven NAX kernels. The unchanged repeat skipped compilation in 0.53 seconds.

On macOS 27.3, Make built Debug at `3c5d3b7` in 388.64 seconds. The build used Xcode 27.3 for the Metal library and reused the SwiftLM Release binary and seven NAX libraries. The unchanged repeat skipped compilation in 0.49 seconds. A separate SwiftLM build took 732.83 seconds including lint, dependency resolution, compilation and fresh Metal and NAX builds. At `4a9a817`, the full Debug build took 527.02 seconds. It recompiled SwiftLM Release in 191.72 seconds, reused the Metal and NAX libraries and skipped compilation on the unchanged repeat in 0.53 seconds. At `ac2c313`, the full Debug build took 733.82 seconds and the unchanged repeat skipped compilation in 0.70 seconds. SwiftLM Release compilation took 273.51 seconds. Make reused the Metal libraries and all seven NAX kernels.

Local verification used temporary copies of swift-makefile, Periphery and LMD’s build wrappers with different process waits. Clang rejected an invalid dependency tree in the shared compilation cache. The successful runs disabled the SwiftPM compilation cache and passed all five lint checks.

The isolated `Interactive` broker used Darwin to inspect orphaned helpers and native macOS APIs to sample battery and memory. The sampler appended six records in 82 seconds with all 29 fields. Battery power changed from 6.49 to 4.80 watts, and page-in counts increased across all six samples. One sample reported zeros for the separate macmon readings. The terminal tests verified window resizing and restoration after SIGTERM.

The local Release smoke run at `75e3a04` took 259.64 seconds, including 171.29 seconds for SwiftPM compilation. The run reused SwiftLM, the Debug Metal bundle and all seven NAX libraries. The unchanged repeat skipped compilation and passed in 2.47 seconds. Switching back to Debug rebuilt the selected configuration and passed smoke in 115.93 seconds. Release video smoke received a nonempty response from Qwen3.5 0.8B Q4_K_M with a Q8_0 projector. The [runner 5 build](https://github.com/agoodkind/lmd/actions/runs/49072789425/job/150950294597) at `81f7358` took 279 seconds for its Release step with populated caches. The local smoke timings include different work on different hardware.

Make built Debug in 359.65 seconds after MLX and SwiftLM patch changes. It rebuilt SwiftLM, Metal and seven NAX libraries. The next build skipped compilation in 0.80 seconds. The first Debug build in this checkout took 2,233.74 seconds with dependency setup and concurrent test work. Neither Debug run measures the cached Release job at `81f7358`.

The first local Debug build with separate shader cache keys took 351.56 seconds. The DeepSeek-OCR patches changed the SwiftLM executable checksum. The next Debug build reused the SwiftLM CMake library, the Tuist Metal bundle and all seven NAX libraries. All nine shader checksums matched. That build took 239.80 seconds. The runs included different source changes and concurrent tests, so their elapsed times do not isolate compilation savings. The seven tool tests covered compiler and SDK identity, changed headers, missing files, corrupted cache entries and toolchain mount paths.

The first PDF request timed out after 182 seconds. Two process samples showed Apple Vision waiting for the Neural Engine compiler. A separate Chat Completions request returned both page labels in 132.93 seconds. The repeated test recognized both labels in Chat Completions, Messages and Responses in 3.59 seconds total. These measurements include rendering and HTTP. They do not isolate recognition time or demonstrate Neural Engine inference.

After a one-page warmup, the broker handled five requests for the same 32-page PDF. Apple Vision read the rendered pages. Each page contained a word, a number and a branching diagram. On every run, the output matched all 16 selectable labels and all 16 raster labels in page order without omissions or duplicates. The check scored the labels only. Median HTTP latency was 5.864 seconds and the 95th percentile was 7.707 seconds. The broker rejected a malformed PDF with HTTP 400 and a 65-page PDF over the page limit with HTTP 413.

### Inference checks

MLX Swift LM passed 195 XCTest tests and 99 Swift Testing tests at `191bdfa` with patches through `0023`. With patches through `0035`, a targeted run passed 131 XCTest and 44 Swift Testing tests, including LoRA, normalized greedy selection, cache geometry and packed word comparisons against scalar indices. Another 69 Qwen vision tests passed against the same build. MLX Swift passed all eight protection tests on Metal. The test result verifier confirmed that all six protected suites ran without skips. A separate multi-token prediction run passed 86 tests and skipped the optional greedy verification benchmark. The benchmark passed separately with sequential and batched verification across block sizes 2, 4 and 8.

The following checks used synthetic checkpoints or small fixtures on one M5 Max. Each row covers the stated behavior. The tests did not measure production Qwen4 throughput.

| Capability | Current evidence | Remaining work |
| --- | --- | --- |
| Parallel prediction | Qwen3.5 verified proposals for unequal prompts in one batch. A rejected proposal restored the affected row's recurrent checkpoint. Streamed Qwen3.5 MoE restored independent prediction caches after cancellation and stopped a short expert read before output. Qwen2 restored target and draft prefixes across a change from one slot to two with native, BF16 and INT8 attention. | Compare acceptance rates on trained heads. |
| Active SSD attention | The Qwen2 broker compared two concurrent ordinary requests and two standard drafts with serial output. Each request used a separate store under one quota. A rejected proposal rolled back across a tile boundary. | Measure sustained disk throughput under load. |
| Compressed batches | Dense Qwen2 and Qwen3 tests compared late admission with serial output. The INT8 and BF16 follow-up restored a 32-token page including four generated tokens. Qwen3.5 dense, MoE and Qwen3-Next paired INT8 attention with FP32 or BF16 recurrent state. Affine tests covered four and eight bits. A TurboQuant row restored 8,193 tokens from disk alongside a short native row. | Measure longer mixed workloads. |
| Prediction with compressed attention | The native Qwen prediction head kept a separate cache at all seven TurboQuant widths. The isolated broker restored a 64-token prefix for dense and streamed MoE targets. Both matched eight reference tokens. BF16 and INT8 targets also matched cold generation after restart. | Measure task quality after lossy compression. |
| Streamed drafts | Qwen4 DFlash2 tests compared concurrent rows with serial execution before and after cancellation. A failed expert read stopped both rows before output. The broker restored two tokens with BF16, INT8 and NVFP4 attention. All nine generated tokens matched each cold run. Qwen3.5 MoE GGUF and safetensors kept prediction weights resident while streaming target experts. | Measure physical reads on larger checkpoints. |
| Qwen3 Omni video | The broker counted eight prompt tokens for two frames and twelve for four frames. Separate WAV audio added three tokens to the two-frame request. The processor requires separate requests for still images and video. | Compare trained audiovisual responses. |
| Qwen4 | Upstream Qwen4Exp implements text inference. The separate Qwen4 MoE implementation supports draft feature capture, per-request verification and multimodal inputs. | Verify trained model compatibility and long contexts. |
| Multi-token prediction | Dense and MoE Qwen3.5 GGUF checkpoints with one embedded prediction layer proposed tokens using the upstream iterator. The tests rejected incomplete heads and exercised attention and recurrent rollback. SwiftLM counted accepted drafts through the final emitted token when a client stop or a model stop ended a round early. A synthetic Qwen3.5 broker test matched ordinary output for eight tokens in buffered and streaming chat and text. MTP accepted three proposals per request. With 20 prompt tokens and a 128-token context, each longer request generated 108 tokens and accepted 53 proposals. | Verify sampled distributions with a trained prediction head. |
| Speculative sampling | Across 4,000 seeded trials, each first-token frequency differed from its target probability by less than 0.03. After acceptance, each second-token frequency differed by less than 0.05. | Compare longer sampled replies with multiple draft families. |
| Streamed candidate trees | Two Qwen4 requests each matched nine resident tokens. Each draft selected 26 candidates over seven verification cycles. The verifier evaluates one token per active request at a time and limits each pass to 32 rows. | Measure how expert cache misses affect the cost of longer branches. |
| Compressed external drafts | Qwen2 targets used four-bit and eight-bit affine attention or 3.5-bit TurboQuant. After a rejection, each row trimmed the target and native draft independently. Concurrent broker replies matched serial output after restoring 64 prompt tokens from disk. | Compare acceptance rates with trained checkpoints. |
| Compressed media | Qwen2.5-VL and Qwen3-VL tests joined image and video requests with different rotary positions. BF16, INT8 and both affine widths matched serial decoding. The Qwen3-VL broker also restored distinct image prefixes with 3.5-bit TurboQuant beyond 8,192 tokens. | Check trained visual accuracy after compression. |
| SpecPrefill | SpecPrefill runs alone because a prompt's position offsets affect the shared model. A synthetic Qwen2 target skipped 6,848 of 8,748 prompt tokens. Buffered and streaming requests returned identical replies. A separate 8,360-token prompt retained the long system instruction. SwiftLM tests verified that queued chat and text requests canceled while scoring continued. | Measure longer prompts with a smaller compatible scorer. |
| Qwen4 safetensors expert streaming | The streamed and resident models chose the same tokens during prefill and two decode steps with FP32 and packed 4-bit experts. The allocator test measured 64 KiB per 48 KiB projection. With SwiftLM patch `0020`, the broker returned identical eight-token chat and text replies in both modes. The expert cache peaked at its 49,152-byte reservation after 44 evictions. A streamed 12-token prompt generated 116 tokens at a 128-token context limit. | Measure physical disk reads on larger checkpoints. |
| GGUF expert streaming | MLX Swift LM matched resident prefill and decode logits within tolerance and selected the same greedy tokens with merged, separate and mixed-precision expert projections. The split-shard test also stayed within the expert cache budget. A separate test rejected an in-place overwrite at the next cache miss. The isolated broker generated 12 tokens for each of four Qwen4 and Qwen3.5 MoE fixtures in both modes. Reply text, completion counts and reported log probabilities matched for every pair. | Measure sustained throughput and physical reads on trained checkpoints. |
| Gemma 4 video | The final scores for one frame matched the image scores within relative and absolute tolerances of 0.00001. Both shared and separate output weights passed. | Measure trained video accuracy. |
| GGUF video projectors | The broker returned identical four-token replies for synthetic mixed Q4_0 and Q8_0 projectors and their floating-point equivalents. The four-frame prompts used 136 tokens for Qwen3.5 dense and MoE and 164 for Qwen4Exp. | Check trained MoE projectors. |
| Trained vision projector | LMD paired [Qwen3.5 0.8B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0) with [Q8_0 vision weights](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/1c0b5292de5ccd62235595d1557c0d70d46c3d9d). It recognized black and white images separately and together in either order. The broker sampled four frames at 2 fps from each clip and correctly identified red and blue. The Qwen3.5 GGUF with a prediction head stopped ordinary and MTP generation after the client disconnected at six text fragments. Each follow-up request sampled four frames and returned red. The broker reported 153 prompt tokens and one generated token in both cases. | Measure sustained cancellation on longer clips. |
| Prism | Synthetic PQ2_0 blocks, signed rotations, inverse embedding lookup and malformed metadata tests passed. The catalog and loader tests distinguished Bonsai 2 from 2.5 for model-prefixed BF16 and Q8_0 projector filenames, rejected ambiguous matches and honored explicit pairs. | Verify trained Bonsai checkpoints. |
| GGUF embedding rows | With patch `0024`, 46 XCTest tests and 15 Swift Testing tests passed. They covered eviction, packed rows, inverse Prism rotation, Qwen4 n-gram tables, tied output weights and Qwen3.5 rollback after compiled verification. | Measure memory during long prompts with large input tables. |
| LoRA | A synthetic Qwen2 model produced the same 16 output tokens with equivalent MLX and PEFT adapters. The same adapter reused 15 of 26 prompt tokens after a reload. Reversing the weight update changed the output and reused zero tokens. The broker rejected a stale digest and mismatched PEFT target before replacing the loaded model. The revised 256-token budget reserved 524,265 bytes and covered each adapted run, including the 490,320-byte maximum. | Verify trained adapter quality. |
| DeepStack | A synthetic dense Qwen3-VL checkpoint produced different logits when the projector supplied intermediate image features. | Verify trained projectors. The loader rejects DeepStack for Qwen3.5 and Qwen4. |
| Weight conversion | The broker generated eight tokens from each converted Qwen2 fixture. The FP16 weights occupied 225,072 bytes. Affine 4-bit used 69,126 bytes, MXFP4 used 64,091, MXFP8 used 119,434 and NVFP4 used 67,571. The CLI rejected repeat writes and preserved the source checksum. A GLM4 MoE Lite test kept a 64-wide projection in FP32 and quantized a 128-wide projection. | Compare generation on additional trained checkpoints. |
| Compressed prompts | Tests compared continuations after RAM and disk restoration at 2, 2.5, 3, 3.5, 4, 6 and 8 bits. An isolated broker restored 8,747 of 8,748 prompt tokens from each source at 2.5, 6 and 8 bits. Each eight-token reply matched its cold reference. Switching from 2.5 to 3 bits forced a miss. Validation rejected ambiguous packed widths, incompatible affine groups and incorrect boundary precision. | Measure compression quality, longer conversations and physical disk writes. |
| Memory | Tests covered output casts, layer casts, attention precision, patch merging and temporary allocations for one image. | Measure longer sessions, overlapping requests, expert stacks and prediction heads. |
| Client behavior | An isolated broker served ten buffered and streaming requests across four APIs. Usage totals matched the server counts even when clients omitted usage events. | Compare long tool histories, token limits and trained model defaults. |
| Chat Completions log probabilities | At `125c9c4`, the isolated broker returned the same three ranked alternatives for each of 16 tokens in buffered and streaming replies. With the stop string `ZQ`, both modes returned only `A` and its scores from `AZQ`. Usage counted three tokens. SwiftLM also verified split UTF-8 characters, hidden tool calls and token order across inline thinking. | Compare probabilities across longer trained conversations. |
| Command-line clients | Claude Code 2.1.346 and OpenCode 2.5.1 returned the requested letter from Qwen3.5 0.8B. OpenCode required an output cap and a shorter agent prompt. Codex 0.177.4+ag.14 completed a Responses turn after LMD combined its two leading developer messages. The model answered about the workspace and did not return the requested letter. | Verify instruction following and multi-turn tool calls with a trained coding model. |
| Tool calls in command-line clients | At `55a6772`, Claude Code 2.1.348, Codex 0.178.0 and OpenCode 2.5.1 each read a local file. A synthetic Qwen2 checkpoint returned `TOOLPASS` only after the client supplied both the matching call ID and the expected file contents. | Compare longer tool histories on a trained model. |
| MCP tool calls | LMD connected to the TypeScript MCP SDK 1.32.2 examples over stdio and Streamable HTTP. Qwen3.5 0.8B requested a greeting for Ada under automatic and named selection. The client executed the call, returned its result with the call ID and received `Hello, Ada!` in both conversations. The model requested integer values 1 and 100, and the counter returned both results. The broker refused unauthenticated discovery and execution of a tool outside the allowlist. | Extend constrained tool arguments beyond paired integer bounds. |
| Decisions | A synthetic Decision 3.0 checkpoint selected the second option in both orders, reported the probability of a true predicate and gave the middle score level the highest probability. A 64-token context rejected oversized prompts before scoring. The broker reported 1,181 input tokens and zero output tokens for all four questions together. | Verify trained decision accuracy. |
| Clef and OpenJev | The broker scored four questions with each synthetic checkpoint and counted 917 input tokens for Clef and 633 for OpenJev. Both reported zero generated tokens. Clef chose the same label after a choice reversal with probability 0.9526. OpenJev selected the second choice in either order with probability 0.8808. With equal Clef scores, LMD selected the first label in request order. | Compare trained answers. |
| Generic chat decisions | A synthetic Qwen3.5 checkpoint with low total answer probability returned four refusals. A second checkpoint selected the expected label after a choice reversal and scored the predicate and ordered levels. With 27 options it selected the second winner across groups of 14 and 13 and reported 664 input tokens. | Verify trained model behavior across templates. |
| Multimodal decisions | At `df19e75`, the broker passed 11 Decision 3.0 checks, nine Clef checks, ten OpenJev checks and ten generic Qwen3.5 checks. These included image choices, video pairs for Decision 3.0, expanded token counts, context rejection and invalid inputs. | Verify trained checkpoints. |
| LiquidAI D1 | Small LFM2-VL and LFM3-VL checkpoints matched native choice, score and predicate probabilities for text and images on both endpoints. Both accepted 512 tokens and rejected 513. The largest probability change between dark and bright inputs was 0.2383 for LFM2-VL and 0.0481 for LFM3-VL. | Verify trained models and Omni inputs separately. |
| DOTS-OCR | The isolated broker returned `OK` and stopped after two tokens on four synthetic requests. Image-only and explicit recognition prompts used 97 tokens, a custom prompt used 35 and a two-page prompt used 107. | Verify OCR accuracy on a trained checkpoint. |
| Speech | The broker listed 49 local voices and produced a 31,644-byte mono WAV at 22,050 Hz with Samantha. At `5d62aa7` a WebSocket client streamed 77 chunks of 16 kHz mono PCM. Apple Speech returned one segment before the client sent stop. The two segments reproduced the expected sentences and matched the final reply. After a disconnect, the next session became ready in 713 ms. HTTP requests succeeded before, during and after the stream. | Verify live input with overlapping speakers. |
| Voice selection and realtime transcription | The broker rejected an unknown voice and produced distinct 22,050 Hz mono WAV files for Samantha and Daniel. The decoder verified every sample. A WebSocket client sent 136 chunks from a 33.76-second recording. All six updates arrived before the client stopped the stream. Apple Speech substituted one of 72 words. | Verify additional languages and voices. |
| Speaker identification | The broker attributed all 72 words correctly across six labeled clips when Samantha and Daniel took turns. During 4.7 seconds of overlapping speech, it detected both speakers in 232 of 235 reference intervals of 20 ms each without reporting overlap outside those intervals. Apple Speech recognized 56 of 72 words. Using the preceding voice to resolve ties during continuous speech improved attribution from 46 to 55 of those 56 words. | Apple Speech omitted all 14 words of Daniel’s overlapping sentence. The activity intervals identify simultaneous speakers independently of the transcript. |
| Uploaded recordings | The broker transcribed a 1,226,944-byte WAV of repeated synthetic speech. All ten streamed segments together matched the expected 419 characters and the nonstreaming response. Invalid audio and requests for streaming speaker labels returned HTTP 400 with explanations. | Verify cancellation during long recordings. |
| Benchmarks | The CLI recorded token counts and output event gaps for four requests at concurrency two. The reference backend tests checked model identity and separate results for oMLX and Splash. | Compare matched cache states, longer prompts and sustained loads. |
| Distributed inference | All seven CPU and Metal runs matched 12 greedy token IDs. Both local decoding runs restored 5,120 bytes of attention state. Three local TCP Ring processes each verified five sums of 4,096 integers. | Measure worker scheduling and transport on longer prompts. |

### Trained speculative decoding

The isolated broker ran LMD Debug at `976f1f4` on an M5 Max with 128 GiB of memory. Each request used a cold prompt cache, a 2,048-token context, greedy decoding, seed 13 and `ignore_eos`. The 1,024-token prompt asked for a Python function that computes Fibonacci numbers. After one warmup, each configuration ran five times in sequence. Each speculative reply matched the ordinary reply text and completion count.

The Qwen runs used the same [Qwen3.5 0.8B MTP Q4_K_M checkpoint](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF/tree/cf8a611f6ed2c2060046219a19f12cd3d5ecd67c) with and without the prediction head. The SmolLM runs paired [360M Instruct 4-bit](https://huggingface.co/mlx-community/SmolLM-360M-Instruct-4bit/tree/1fb1b2e594df1a66f1a08d820d3fb730d405a479) with [135M Instruct 4-bit](https://huggingface.co/mlx-community/SmolLM-135M-Instruct-4bit/tree/642e06afe3fab57fd6cc518637c471af0a569e1e).

Latency includes the complete HTTP response. Throughput divides all output tokens by the sum of request durations. The 95th percentile uses the slowest of five requests.

| Target | Mode | Output tokens | Accepted / proposed | Median (s) | p95 (s) | Tokens/s | Peak MLX bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 | Ordinary | 128 | N/A | 1.747 | 1.752 | 73.99 | 2,719,762,260 |
| Qwen3.5 | MTP | 128 | 305 / 325 | 1.755 | 1.787 | 73.01 | 5,287,335,924 |
| Qwen3.5 | Ordinary | 512 | N/A | 5.882 | 6.128 | 86.47 | 2,719,762,264 |
| Qwen3.5 | MTP | 512 | 1,245 / 1,305 | 6.043 | 6.087 | 84.87 | 5,287,336,020 |
| SmolLM | Ordinary | 128 | N/A | 0.845 | 0.856 | 163.14 | 1,011,168,288 |
| SmolLM | Standard draft | 128 | 430 / 855 | 1.515 | 1.585 | 87.89 | 999,037,696 |

Neither draft improved throughput on this prompt. MTP exceeded its reservation by 515,527,508 bytes at 512 output tokens. MLX Swift LM patch `0053` now computes vocabulary scores only for the final group of prompt positions and keeps all hidden states for the draft. A separate direct iterator test matched all 128 and 512 token IDs between ordinary and MTP generation. With the same end-token suppression as the broker, the 512-token run accepted 249 of 261 proposals and reproduced the broker reply.

A synthetic target repeated its previous token with probability 0.75. The draft always proposed zero. With 64 seeds and 64 tokens per seed, DFlash and DFlash2 each matched all 4,096 ordinary token IDs. Each accepted 1,764 of 6,804 proposals, including 292 blocks with partial acceptance. The observed repeat rates were 75.7% after zero and 74.2% after one.

### Standard draft text completions

The isolated broker ran SwiftLM through `0062` and MLX Swift LM through `0063` with the SmolLM pair. A 31-token Python prompt used a 2,048-token context, greedy decoding and seed 13. Both speculative modes matched the ordinary 48-token reply. A separate stop string ended the response after four tokens. The buffered and streaming responses excluded the stop string and counted only the two accepted drafts within those four tokens.

| Request slots | Accepted / proposed at 48 tokens | Accepted / proposed at the stop |
| --- | ---: | ---: |
| 1 | 36 / 50 | 2 / 12 |
| 2 | 35 / 49 | 2 / 12 |

Each request ran alone. The two-slot configuration exercised the batcher without concurrent traffic.

### Vision with multi-token prediction

The broker paired the 8-bit Qwen3.5 0.8B target with a prediction head from the Q4_K_M MTP checkpoint. The original 8-bit checkpoint declared a prediction layer but omitted its weights. A local conversion verified the reloaded head against all 27 source tensors, including six affine projections.

A 32 × 32 blue frame and a prompt asking for objects of the same color used 102 input tokens. With a 1,024-token context, greedy decoding and seed 13, ordinary decoding and MTP produced the same 32-token reply in buffered and streaming requests. The reply identified blue. At `df3a7b1`, MTP accepted 14 of 16 proposals per request. MLX peaked at 1,477,345,464 bytes against a reservation of 1,626,026,138 bytes. SwiftLM rejected unreadable image data and refused the valid image after a text-only reload.

A synthetic SwiftLM test kept the prompt tokens fixed and reversed the sign of the image input. Each image produced a different seven-token sequence. MTP matched ordinary decoding and accepted three proposals for each image.

At `6766f4c`, the broker also processed a red image and a blue image together in both orders. With a 1,024-token context, 512-token prompt chunks and seed 13, all eight buffered and streaming requests identified both colors in order. Each used 169 prompt tokens and three output tokens. MTP accepted four of eight proposals. SwiftLM reported a port conflict during the first load. The retry used a new port.

LMD counts Metal allocation rounding for the fused recurrent projections once per model and the image workspace once per slot. Each row reports the highest MLX allocation for that load. The percentage compares the reservation minus the peak with the peak.

| Load | Reservation (bytes) | Peak (bytes) | Margin |
| --- | ---: | ---: | ---: |
| Ordinary, before correction | 1,464,772,055 | 1,525,278,240 | -3.97% |
| Ordinary, after correction | 1,540,526,784 | 1,525,275,496 | 1.00% |
| MTP, after correction | 1,674,517,891 | 1,624,555,603 | 3.08% |

A separate request loaded the model automatically without a context limit. The broker reserved 1,553,633,984 bytes and MLX peaked at 1,514,031,417 bytes. The estimate uses the processor’s default 1,280-token image budget. It remains a lower bound for longer prompts.

At `ac2c313`, the isolated `Interactive` broker ran the Qwen3.5 0.8B Q4_K_M GGUF with its embedded prediction head and the Q8_0 vision projector. LMD Debug ran SwiftLM Release on an M5 Max with 128 GiB of memory. Each request used one slot, a 1,024-token context, a prefill step of 512, greedy decoding, seed 13 and a cold prompt cache.

MTP matched ordinary reply text, output counts and finish reasons in all 16 buffered and streaming comparisons. Both modes identified the colors in either order and the new color in the follow-up turn. Each row covers eight requests per mode.

| Image prompts | Prompt tokens | MTP accepted / proposed | Ordinary MLX peak (bytes) | MTP MLX peak (bytes) |
| --- | ---: | ---: | ---: | ---: |
| One or two images in one turn | 102 or 169 | 58 / 74 | 3,050,182,584 | 3,672,308,552 |
| One image per user turn | 196 or 657 | 106 / 134 | 2,573,837,080 | 3,702,701,804 |

With `language_only`, SwiftLM rejected an image and accepted 14 of 16 proposals for a 32-token text reply. Synthetic tests verified both dense and mixture-of-experts GGUF image requests. The trained checkpoint used a dense model.

SwiftLM keeps all the hidden states that the prediction head needs and calculates vocabulary scores for the final group of prompt rows. It finishes evaluating these rows before converting the dense vocabulary weights to FP32. With a 509-token image prompt, ordinary decoding tied “ A” and “ Sky” at token 17. Verifying two positions together gave “ Sky” a slightly higher score. Greedy verification now evaluates each position separately before accepting or rejecting the proposal. Both direct iterators matched all 288 token IDs across nine prompt lengths from 257 to 989 tokens.

The broker repeated each history with a 32-token output limit. Both modes matched on all 16 histories across the two context limits. The first two rows compare the same nine histories before and after the changes. The remaining rows cover seven shorter histories.

| Context | Mode | Peak at `87f0fd8` (bytes) | Peak at `ac2c313` (bytes) | Reservation (bytes) |
| ---: | --- | ---: | ---: | ---: |
| 1,024 | Ordinary | 4,128,498,860 | 2,746,628,564 | 3,527,637,248 |
| 1,024 | MTP | 5,482,350,344 | 3,706,319,391 | 4,430,248,192 |
| 512 | Ordinary | N/A | 2,696,051,732 | 3,487,791,360 |
| 512 | MTP | N/A | 3,678,319,190 | 4,415,568,128 |

The 509-token timing test ran one warmup and five measured 128-token replies per mode. All ten measured replies matched. MTP accepted 60 of 67 proposals per reply and took longer than ordinary decoding. Each pair of verified positions requires two target calls.

| Mode | Median request (s) | p95 (s) | Aggregate output tokens/s |
| --- | ---: | ---: | ---: |
| Ordinary | 1.386 | 1.420 | 92.13 |
| MTP | 1.837 | 1.852 | 69.53 |

### Vision with DFlash

The broker ran the trained Qwen3.5 0.8B Q4_K_M model, Q8_0 projector and Moonlight556 draft with a 1,024-token context, 512-token prefill steps and 16-token draft blocks. Each of 13 prompts ran once with streaming and once without it. Ordinary and speculative decoding returned the same text and token counts for all 26 pairs. Prompts contained 102 to 989 tokens. The target accepted 418 of 3,458 proposals. Direct comparison on nine histories matched all 288 output IDs.

With a 509-token history, evaluating the vocabulary projection at each verification step reduced peak MLX memory from 18,658,182,316 to 2,767,768,284 bytes. The full set of 26 requests peaked at 3,229,816,883 bytes against a 3,728,709,990-byte reservation.

### Full-context draft comparison

The broker repeated the cold-cache Fibonacci comparison with 1,024 prompt tokens. The 128-token runs used `ee83dfc` and the 512-token runs used `a7a9b2e`. The Qwen3.5 0.8B Q4_K_M target used the same checkpoint within each pair. The DFlash pair used the text weights without the embedded prediction head. Each configuration ran one warmup and five measured requests. Every speculative reply matched the corresponding ordinary reply and completion count.

| Checkpoint | Mode | Output tokens | Accepted / proposed | Median (s) | p95 (s) | Tokens/s | Peak MLX bytes | Chip power (W) | GPU peak (°C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text | Ordinary | 128 | N/A | 1.560 | 1.600 | 82.41 | 2,517,075,892 | 36.5 | 70.9 |
| Text | DFlash | 128 | 270 / 5,290 | 2.271 | 2.318 | 56.33 | 2,848,795,312 | 54.2 | 75.2 |
| MTP | Ordinary | 128 | N/A | 1.710 | 4.667 | 56.01 | 2,719,762,148 | 31.7 | 67.2 |
| MTP | MTP | 128 | 305 / 325 | 1.605 | 1.639 | 79.54 | 4,065,155,376 | 25.7 | 64.9 |
| Text | Ordinary | 512 | N/A | 5.197 | 5.576 | 96.85 | 2,517,075,792 | 59.0 | 76.7 |
| Text | DFlash | 512 | 1,345 / 17,985 | 7.055 | 7.164 | 73.14 | 2,851,482,864 | 56.0 | 75.8 |
| MTP | Ordinary | 512 | N/A | 5.746 | 5.845 | 89.15 | 2,719,762,248 | 48.9 | 69.3 |
| MTP | MTP | 512 | 1,245 / 1,305 | 5.832 | 5.853 | 87.98 | 4,065,154,988 | 46.5 | 67.3 |

DFlash increased median latency at both lengths. MTP reduced median latency by 6.1% at 128 tokens and increased it by 1.5% at 512 tokens. One ordinary 128-token request on the MTP checkpoint spent 2.240 seconds processing the prompt and 2.253 seconds generating the reply. That request lowered the aggregate throughput of the control. The measurements include it.

The client repeated one 128-token text control request and one 512-token warmup after it detected competing work. Power values use the median of 10 to 30 distinct system samples per configuration. Temperature values use the highest sampled GPU average. Both include other processes.

### Trained DFlash across prompts

DFlash reduced median request time for perfect squares and repeated words at both output lengths. Ordinary decoding finished sooner for Python Fibonacci code and a bird guide. All 80 measured pairs matched on reply text, reasoning, finish reason and token count.

At `c2ccaa1`, LMD Debug ran SwiftLM Release on an M5 Max with 128 GiB of memory. The isolated `Interactive` broker used one slot, a 2,048-token context, the Qwen3.5 0.8B Q4_K_M text checkpoint and Moonlight556’s Qwen3.5 0.8B DFlash draft. Each request used greedy decoding, seed 13, a unique cache salt and `ignore_eos`. The Fibonacci prompt used 1,024 tokens, the bird guide used 1,028 and the other prompts used 1,032. Each mode ran one warmup and five measured requests per prompt and output length.

The first run measured wall time for complete Chat Completions requests. The client ran ordinary decoding first at 128 tokens and DFlash first at 512 tokens. Each pair lists ordinary decoding first and DFlash second. Throughput divides total output tokens by total request time. With five measurements, the nearest-rank 95th percentile equals the maximum.

| Prompt | Output tokens | Median (ms) | p95 (ms) | Tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Fibonacci | 128 | 1,359 / 1,782 | 1,361 / 1,798 | 94.5 / 71.8 |
| Squares | 128 | 1,352 / 617 | 1,354 / 632 | 95.0 / 206.2 |
| Repeated words | 128 | 1,346 / 728 | 1,366 / 733 | 94.8 / 176.1 |
| Bird guide | 128 | 1,343 / 2,057 | 1,353 / 2,066 | 95.2 / 62.2 |
| Fibonacci | 512 | 4,970 / 5,660 | 4,994 / 5,691 | 102.8 / 90.5 |
| Squares | 512 | 4,982 / 1,180 | 5,001 / 1,219 | 102.9 / 431.4 |
| Repeated words | 512 | 4,977 / 1,523 | 4,988 / 1,547 | 103.0 / 335.6 |
| Bird guide | 512 | 4,921 / 7,135 | 4,934 / 7,198 | 105.4 / 72.0 |

For 512 output tokens, DFlash ran 48 verification cycles per squares request and 306 per bird guide request. After a rejection, Qwen3.5 restores the recurrent state and recomputes the committed tokens. Replay time includes that work and any wait for the next draft. Draft time measures host submission, including prefetch. Acceptance counts cover five requests. Each phase time reports the median per request.

| Prompt | Output tokens | Accepted / proposed | Output tokens per cycle | Draft (ms) | Verify (ms) | Replay (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fibonacci | 128 | 270 / 5,290 | 1.73 | 50 | 861 | 759 |
| Squares | 128 | 535 / 1,515 | 6.10 | 15 | 278 | 225 |
| Repeated words | 128 | 510 / 1,900 | 4.92 | 17 | 332 | 277 |
| Bird guide | 128 | 205 / 6,130 | 1.47 | 56 | 1,003 | 883 |
| Fibonacci | 512 | 1,345 / 17,985 | 2.11 | 171 | 2,769 | 2,562 |
| Squares | 512 | 2,320 / 3,560 | 10.67 | 32 | 716 | 317 |
| Repeated words | 512 | 2,270 / 4,280 | 8.83 | 40 | 712 | 652 |
| Bird guide | 512 | 1,030 / 22,790 | 1.67 | 213 | 3,513 | 3,203 |

A separate run reversed the order of the modes. A Swift client sampled system power and seven GPU sensors through SMCKit every 250 ms during each request. Each pair lists ordinary decoding first and DFlash second. Power includes all processes. The GPU column reports the highest mean across the seven sensors. macOS reported nominal thermal state before and after each request.

| Prompt | Output tokens | Median system power (W) | Peak GPU mean (°C) |
| --- | ---: | ---: | ---: |
| Fibonacci | 128 | 69.9 / 68.8 | 68.5 / 64.7 |
| Squares | 128 | 69.5 / 65.5 | 69.6 / 66.5 |
| Repeated words | 128 | 73.3 / 72.2 | 70.9 / 67.3 |
| Bird guide | 128 | 72.0 / 69.4 | 72.2 / 69.5 |
| Fibonacci | 512 | 69.2 / 83.3 | 70.0 / 77.1 |
| Squares | 512 | 69.2 / 81.3 | 71.5 / 77.7 |
| Repeated words | 512 | 69.6 / 82.4 | 72.4 / 78.0 |
| Bird guide | 512 | 68.9 / 80.5 | 72.6 / 78.7 |

The highest MLX allocator readings across the second run were 2,517,075,788 bytes for ordinary decoding and 2,878,979,807 bytes for DFlash. Each reading includes earlier requests since the last model load.

### Seeded Qwen3.5 DFlash replies

At `3c5d3b7`, LMD Debug ran SwiftLM Release on the M5 Max. The isolated broker repeated each prompt with seeds 0 through 127. Ordinary decoding and serial DFlash used the same Qwen3.5 0.8B Q4_K_M target, one slot, a 2,048-token context, temperature 0.85, top-p 0.9 and top-k 20. The DFlash requests used the Moonlight556 draft. Every request started with a cold prompt cache and generated 16 tokens with thinking off and `ignore_eos` on. Turning on preemption reproduced all 256 DFlash replies and the same acceptance totals.

| Prompt | Input tokens | Identical replies at the same seed | Distinct replies per mode | Accepted / proposed | Verification cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start a story about an animal finding a home | 30 | 123 / 128 | 128 | 310 / 13,386 | 1,738 |
| List perfect squares | 46 | 128 / 128 | 42 | 1,233 / 6,803 | 815 |

For the story prompt, the observed frequency of any first character differed by at most one reply between modes. Two seeds differed within the first eight characters. The squares prompt produced identical reply frequencies. These comparisons use the text that Chat Completions returned. The endpoint omits the original token IDs.

### Hybrid SpecPrefill

LMD Debug at `b35a105` ran SwiftLM Release on an M5 Max with 128 GiB of memory. Both modes used the [Qwen3.5 0.8B 8-bit target](https://huggingface.co/mlx-community/Qwen3.5-0.8B-8bit/tree/87e768fbfa03994095f3d14527c80c5ae70c5758). SpecPrefill used the [4-bit checkpoint](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/tree/da28692b5f139cb0ec58a356b437486b7dac7462) to score the prompt. The isolated broker used a 10,240-token context, 512-token prefill steps, greedy decoding and seed 13. Each group ran one warmup and five sequential requests with distinct cache salts. Every request started with a cold prompt cache.

Both modes retrieved the passphrase from the middle of the prompt on all five trials. Both produced identical 128-token replies to a separate writing prompt with `ignore_eos`. SpecPrefill skipped 6,944 tokens per request. Scoring with a second model of the same size took longer overall than ordinary prefill on both prompts.

| Task | Mode | Input tokens | Output tokens | Median (s) | p95 (s) | Tokens/s | Peak MLX bytes | Chip power (W) | GPU peak (°C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | Ordinary | 8,702 | 1 | 1.616 | 1.684 | 0.62 | 2,391,753,290 | 23.7 | 81.5 |
| Retrieval | SpecPrefill | 8,702 | 1 | 1.805 | 1.966 | 0.55 | 2,694,050,374 | 29.4 | 77.3 |
| Writing | Ordinary | 8,703 | 128 | 2.256 | 2.361 | 56.01 | 2,391,753,290 | 24.6 | 79.6 |
| Writing | SpecPrefill | 8,703 | 128 | 2.681 | 2.711 | 48.31 | 2,694,051,272 | 23.5 | 94.5 |

Latency covers the entire HTTP response. The slowest trial supplies p95. Throughput divides all generated tokens by total request time. Each process retained its MLX peak across both tasks. Chip power reports the median of system samples before, during and after each request. GPU temperature reports the maximum. The samples include other processes.

In a separate conversation, buffered and streaming replies repeated the system passphrase. After a prompt edit, SwiftLM restored 25 dense prefix tokens and skipped 6,912 of 8,640 tokens. The sparse cache did not replace the dense prefix.

A separate direct MLX run used the 4-bit scorer with 8,680 zero token IDs and 512-token prefill steps. The difference between peak and active memory after each chunk rose from 145,997,896 bytes at 8,192 tokens to 730,546,518 bytes after the final 488 rows. MLX can allocate attention scores, masked scores and probabilities separately on shorter chunks. The initial estimate reserved 1,671,726,551 bytes for ordinary prefill and 2,472,266,462 bytes for SpecPrefill. Fresh hosts with the revised reservations at `1dddea6` used SwiftLM through `0060` and MLX Swift LM through `0063`. Both modes matched the original replies.

| Mode | Revised reservation (bytes) | Peak MLX bytes | Margin |
| --- | ---: | ---: | ---: |
| Ordinary | 2,964,096,471 | 2,362,393,806 | 25.5% |
| SpecPrefill | 3,765,690,078 | 2,694,050,934 | 39.8% |

### Prompt restoration

At `b7e0c72`, SwiftLM compared two 1,059-token branches with 1,024 common tokens. Both snapshots shared eight 128-token blocks. Each branch retained its own tail, recurrent state, checkpoints and calibration. The tests compared the exact tensor and metadata hashes after RAM eviction, disk restoration, partial replay at 1,025 tokens and eviction of the other branch.

The table uses MiB. SwiftLM counted retained tensors once per distinct block. MLX measured active allocations after both saves. macOS counted disk writes for the test process during each save, including fixture generation.

| Model | Attention | Shared | Retained | MLX active | First save | Second save |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense | BF16 | 48.00 | 51.28 | 54.00 | 49.68 | 1.65 |
| Dense | INT8 | 24.38 | 26.04 | 27.40 | 25.31 | 0.84 |
| Dense | NVFP4 | 13.50 | 14.42 | 14.43 | 14.05 | 0.47 |
| Hybrid | BF16 | 12.00 | 87.35 | 90.00 | 49.72 | 37.69 |
| Hybrid | INT8 | 6.09 | 81.04 | 83.35 | 43.64 | 37.49 |
| Hybrid | NVFP4 | 3.38 | 78.14 | 80.12 | 40.84 | 37.40 |

MLX reported zero active bytes after eviction in all six cases. After both disk restores, active bytes matched the values after both saves. The hybrid fixture used six attention layers and 18 recurrent layers. The dense fixture used 24 attention layers.

At `c4e1f2c`, the isolated broker reused 532 of 533 prompt tokens from RAM and disk at both four-bit and eight-bit affine precision. Changing the precision forced a miss. The two precisions produced different continuations. An edit reused 487 of 504 tokens.

The broker ran the same 188-token prompt on a two-layer synthetic Qwen4 MoE checkpoint with 32 components per attention head. Each configuration started cold and restored 187 tokens from RAM and again after the model host restarted. All 24 replies matched in text and length at 12 generated tokens.

| Attention | Active recurrent state | Saved recurrent state | Snapshot bytes |
| --- | --- | --- | ---: |
| FP32 | FP32 | Exact | 62,139 |
| FP32 | BF16 | Exact | 61,918 |
| NVFP4 | FP32 | Exact | 21,163 |
| NVFP4 | BF16 | Exact | 20,934 |
| NVFP4 | BF16 | INT8 | 21,057 |
| BF16 | FP32 | Exact | 38,233 |
| INT8 | FP32 | Exact | 27,907 |
| INT8 | BF16 | INT8 | 27,797 |

File sizes include metadata and scales. The INT8 representation increased the size of the small BF16 recurrent snapshot. The synthetic prompts test restoration and do not establish accuracy on trained checkpoints.

After the binary update, the broker reused the NVFP4 snapshot that `6f6f704` wrote with BF16 recurrent state.

The four-layer Qwen2 fixture used two KV heads of width 64. Both BF16 and signed INT8 restored 4,114 of 4,115 prompt tokens from RAM and after a model reload. Each edited prompt reused 3,936 of 4,109 tokens. The following counts measure writes that macOS attributed to the SwiftLM process during one request in each condition. They include all process writes.

| Attention | Snapshot handling | Cold bytes | RAM hit bytes | Disk hit bytes |
| --- | --- | ---: | ---: | ---: |
| BF16 | Rewrite at `06417de` | 8,724,480 | 8,462,336 | 8,445,952 |
| BF16 | Reuse identical content | 8,445,952 | 0 | 65,536 |
| INT8 | Rewrite at `06417de` | 4,595,712 | 4,513,792 | 4,530,176 |
| INT8 | Reuse identical content | 4,497,408 | 0 | 81,920 |

Each run used a distinct cache salt for its cold request. A second RAM hit with identical content also recorded zero disk writes at both precisions. With the edited prompt, macOS counted 8,433,664 bytes for BF16 and 4,489,216 bytes for INT8.

For NVFP4 with BF16 recurrent state, a 507-token prompt allowed five of the 12 requested output tokens. SwiftLM rejected a 512-token prompt because the checkpoint limits the combined sequence to 512 tokens.

### Weight conversion on SmolLM

LMD at `6ba60aa` converted [SmolLM 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct/tree/b5f4b394abe60fe0e4d666139e57bfce520302a9) from BF16 on the M5 Max. The original weights kept their SHA-256 checksum. Each conversion preserved the tokenizer file byte for byte and produced finite logits after a fresh load.

MLX Swift LM evaluated the same 406 tokens of synthetic English prose and questions in one pass per model. At each of 405 positions, every model received the same preceding tokens. A match means the model chose the same most likely next token as BF16. Mean KL divergence measures how much the full next-token probability distribution changed, in natural logarithm units. Smaller values indicate closer agreement.

| Weights | Group size | Safetensors bytes | Matches out of 405 | Mean KL divergence |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 | N/A | 269,060,552 | 405 | 0.00000 |
| Affine 4-bit | 64 | 75,790,616 | 281 | 0.34993 |
| Affine 8-bit | 64 | 143,031,258 | 386 | 0.00353 |
| MXFP4 | 32 | 71,564,921 | 264 | 0.49943 |
| MXFP8 | 32 | 138,805,361 | 363 | 0.02395 |
| NVFP4 | 16 | 75,767,381 | 305 | 0.26145 |

This comparison measures agreement on one sample. It does not measure general task accuracy.

### Memory after weight conversion

A fresh model host processed a 48-token chat prompt with a 16-token reply limit, 512-token context and 128-token prefill step. The original estimate at `6ba60aa` skipped Llama’s projection buffers when the converter exempted normalization and rotary embeddings from quantization. At `43d253e`, LMD counted each matrix, scale and bias allocation separately. It reserved partial sums for Metal kernels that divide a projection across threadgroups.

| Weights | Initial estimate (bytes) | Initial peak (bytes) | Revised estimate (bytes) | Repeat peak (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Affine 4-bit | 127,736,335 | 178,938,824 | 508,358,656 | 218,162,176 |
| Affine 8-bit | 194,976,978 | 277,472,240 | 580,087,808 | 304,014,356 |
| MXFP4 | 123,496,493 | 228,375,552 | 550,846,784 | 243,022,868 |
| MXFP8 | 190,736,934 | 285,293,552 | 622,575,936 | 285,293,552 |
| NVFP4 | 127,698,953 | 183,134,152 | 556,266,496 | 204,629,976 |

The revised reservations exceeded the repeated MLX peaks by 91% to 172%. The estimator allows for shorter final chunks and overlapping allocations across all layers. Both runs produced the same reply for each format. MXFP4 stopped before emitting any text. The other formats generated 16 tokens each.

### Cache precision on trained prompts

At `df3a7b1`, the isolated broker used the 8-bit Qwen3.5 0.8B text target with a 512-token prefill step, greedy decoding and seed 13. Each configuration started a fresh process. The 8,702-token retrieval prompt and the 8,703-token writing prompt each started with a cold cache. Explicit BF16 and INT8 used a 10,240-token limit. The other configurations omitted the context cap.

All configurations retrieved the correct passphrase. For the writing prompt, the comparison counts consecutive matching tokens from the start of the 32-token reply. The maximum absolute difference in the chosen token’s log probability covers only that shared prefix. MLX peak memory includes loading and both requests.

| Cache | Matching prefix | Maximum log probability difference | Peak MLX bytes |
| --- | ---: | ---: | ---: |
| Native | 32 | 0.0000 | 2,364,490,824 |
| BF16 | 32 | 0.0000 | 2,364,490,968 |
| Signed INT8 | 27 | 0.0995 | 2,286,339,178 |
| Affine 4-bit | 17 | 0.1642 | 2,031,719,776 |
| Affine 8-bit | 0 | N/A | 2,071,696,688 |
| TurboQuant 2-bit | 28 | 0.5133 | 2,140,751,704 |
| TurboQuant 2.5-bit | 27 | 0.5762 | 2,140,751,704 |
| TurboQuant 3-bit | 27 | 0.3338 | 2,140,751,704 |
| TurboQuant 3.5-bit | 27 | 0.5261 | 2,140,751,704 |
| TurboQuant 4-bit | 27 | 0.2012 | 2,140,751,704 |
| TurboQuant 6-bit | 17 | 0.0544 | 2,140,751,704 |
| TurboQuant 8-bit | 27 | 0.1041 | 2,140,751,704 |

TurboQuant starts after 8,192 tokens. This checkpoint has six full-attention layers. SwiftLM protects the first two and last two with 8-bit affine compression. The middle two use the selected TurboQuant precision. A single writing prompt cannot rank the formats by accuracy.

Both explicit formats use dense attention. Signed INT8 also expands its saved keys and values for the attention calculation. The initial estimates omitted overlapping score buffers. At `6ba60aa`, fresh processes repeated both prompts and reproduced the prior replies.

| Cache | Original estimate (bytes) | Revised estimate (bytes) | New peak MLX bytes |
| --- | ---: | ---: | ---: |
| BF16 | 1,671,726,551 | 2,985,067,991 | 2,364,490,970 |
| Signed INT8 | 1,549,454,711 | 2,883,767,671 | 2,266,501,612 |

### Active attention on SSD

The isolated broker ran a four-layer Qwen2 fixture with a 16,384-token limit and a 64 MiB disk quota. Each request generated 12 tokens without reusable snapshots. The replies at 1,043, 2,067 and 4,115 tokens matched ordinary decoding in text and length. The 8,211-token trial measured storage only. The temporary buffer for file transfers peaked at 65,536 bytes in every trial.

| Prompt tokens | SwiftLM bytes read | SwiftLM bytes written | macOS process bytes read | macOS process bytes written |
| ---: | ---: | ---: | ---: | ---: |
| 1,043 | 28,835,840 | 2,097,152 | 32,968,704 | 2,523,136 |
| 2,067 | 61,865,984 | 4,194,304 | 61,865,984 | 4,194,304 |
| 4,115 | 140,509,184 | 8,388,608 | 140,509,184 | 8,388,608 |
| 8,211 | 348,127,232 | 16,777,216 | 348,127,232 | 16,777,216 |

SwiftLM rereads older attention rows during prefill and generation. The process counters include other I/O during the same request. They do not measure writes inside the SSD controller.

With a 1 MiB quota, a 563-token prompt filled the quota and completed. A longer prompt exceeded it. The broker returned HTTP 507 with an explanation and accepted the next request. A streaming client disconnected at 1,002 of 12,019 prompt tokens and again after four generated tokens. The broker counted both cancellations, released the slot and completed both follow-up requests.

The initial estimate omitted some temporary attention and feed-forward buffers. On the 8,211-token trial it reserved 25,359,838 bytes against a 29,996,952-byte MLX peak. With a 512-token prefill step, the revised estimate reserved 30,340,574 bytes and the repeat run recorded the same peak. These values exclude host process memory.

A separate series used a fresh model host for each prefill size, the same 1,024-token prompt and four generated tokens. The margin measures the excess reservation as a percentage of the observed MLX peak.

| Prefill step | Reserved bytes | Peak MLX bytes | Margin |
| ---: | ---: | ---: | ---: |
| 32 | 21,429,726 | 20,900,808 | 2.5% |
| 64 | 23,430,622 | 22,382,416 | 4.7% |
| 128 | 24,417,758 | 23,545,680 | 3.7% |
| 256 | 26,392,030 | 25,020,268 | 5.5% |
| 512 | 30,340,574 | 28,886,940 | 5.0% |
| 1,024 | 38,237,662 | 36,620,284 | 4.4% |

### Memory measurements

The isolated broker used 32-token prompt chunks and one slot. The table compares the revised estimate before loading with the highest MLX allocation across two runs on the M5 Max. Each run used a fresh model host. Values use MiB rounded to the nearest whole number.

| Checkpoint and request | Context limit | Estimate | Peak |
| --- | ---: | ---: | ---: |
| Qwen2.5 0.5B IQ3_XS, text | 256 | 2,677 | 2,377 |
| Qwen3.5 0.8B Q4_K_M, text | 256 | 2,307 | 2,186 |
| Qwen3.5 0.8B Q4_K_M with F16 projector, one 100 by 100 image | 4,096 | 2,642 | 2,317 |
| Qwen3.5 0.8B Q4_K_M with F16 projector, four video frames | 4,096 | 2,642 | 2,464 |

The model host reported video peaks of 1,366 and 2,464 MiB. The estimate budgets one set of eligible projection conversions per slot. Actual peak use depends on how many buffers Metal retains at once.

A synthetic two-layer Qwen2 model with 512 hidden units used a 12,288-token context. Each request started with a fresh model host. The conversation contained 8,748 tokens. The other prompt contained 8,360 tokens, mostly system instructions. The table compares the reservation with the peak MLX allocation for eight output tokens. The error equals the difference divided by the measured peak.

| Input | Mode | Step | Estimated bytes | Peak MLX bytes | Error |
| --- | --- | ---: | ---: | ---: | ---: |
| Conversation | SpecPrefill | 512 | 192,798,666 | 88,012,960 | 119.1% |
| System instruction | SpecPrefill with ordinary prefill | 512 | 192,798,666 | 137,657,676 | 40.1% |
| System instruction | Ordinary | 128 | 187,782,114 | 179,321,036 | 4.7% |
| System instruction | Ordinary with progress | 128 | 187,782,114 | 180,369,620 | 4.1% |
| System instruction | Ordinary | 512 | 189,354,978 | 179,321,036 | 5.6% |
| System instruction | Ordinary | 1024 | 191,452,130 | 180,292,236 | 6.2% |

Before the changes, the ordinary 128-token step reserved 61,952,994 bytes and peaked at 884,845,908 bytes. A diagnostic run with progress reporting waited for each chunk and peaked at 222,312,660 bytes. MLX now finishes each cache update before scheduling the next chunk and reuses eligible Metal buffers. LMD accounts for old and new history, a layer update and retained snapshots.

A separate six-request sequence used one host for streamed, edited, protected and repeated prompts. Its peak of 179,256,784 bytes stayed within the 192,798,666-byte reservation.

### Converted checkpoint reservations

The broker at `df19e75` used one slot. DeepSeek V4 Flash ran a 4-token prompt and two 129-token prompts per load. MiniMax M3 ran two text, two single-image and two ordered image-pair requests per load. The table gives the highest MLX peak for each prefill step across six DeepSeek loads and seven MiniMax loads. Error equals the reservation minus the peak.

| Fixture | Prefill step | Reserved bytes | Peak bytes | Error in bytes |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash | 4 | 710,384 | 490,608 | +219,776 |
| DeepSeek V4 Flash | 16 | 1,139,444 | 955,256 | +184,188 |
| DeepSeek V4 Flash | 32 | 1,864,772 | 1,484,188 | +380,584 |
| DeepSeek V4 Flash | 64 | 1,864,772 | 1,550,816 | +313,956 |
| DeepSeek V4 Flash | 128 | 2,394,788 | 1,649,560 | +745,228 |
| MiniMax M3 vision | 1 | 280,108 | 176,237 | +103,871 |
| MiniMax M3 vision | 3 | 292,972 | 186,620 | +106,352 |
| MiniMax M3 vision | 4 | 299,404 | 185,227 | +114,177 |
| MiniMax M3 vision | 16 | 376,588 | 168,411 | +208,177 |
| MiniMax M3 vision | 32 | 479,500 | 168,089 | +311,411 |

At `331b176`, DeepSeek reserved 636,964 bytes at step 16 and peaked at 955,128 bytes. The estimator now includes both residual mixes and the intermediate buffers that remain active across layers. MiniMax peaked at 492,849 bytes at step one against a reservation of 280,108 bytes. The GPU test reproduced pending cache writes when SwiftLM reported prompt progress. Each media chunk now waits for its cache writes before the next chunk starts.

### Trained model reservations

The isolated broker used a fresh host and a 2,048-token context for each request. LMD ran the SwiftPM Debug executables and the Release SwiftLM binary with patches through SwiftLM `0051` and MLX Swift LM `0059`. The table compares the estimate before loading with the peak MLX allocation. Each reply matched the reference text and completion count.

| Model | Mode | Prompt | Reply | Estimated bytes | Peak MLX bytes | Margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 0.8B | DFlash | 1,024 | 128 | 3,350,273,378 | 2,843,294,276 | 17.8% |
| Qwen3.5 0.8B | MTP | 1,024 | 128 | 4,771,808,512 | 4,065,154,596 | 17.4% |
| Qwen3.5 0.8B | MTP | 2,047 | 1 | 4,771,808,512 | 4,012,205,468 | 18.9% |
| SmolLM 360M | Ordinary | 1,024 | 128 | 1,180,770,176 | 917,878,912 | 28.6% |
| SmolLM 360M | Standard draft | 1,024 | 128 | 1,309,114,880 | 999,037,696 | 31.0% |

LMD selected [Moonlight556’s Qwen3.5 draft](https://huggingface.co/Moonlight556/Qwen3.5-0.8B-DFlash/tree/0c2dde05fc9f75dfd259b4eb0028bf04fed3abd5) without an override. DFlash accepted 54 of 1,058 proposals. Before SwiftLM limited the vocabulary projection to the prompt tail, both the one-token and 128-token replies peaked at 4,367,496,676 bytes.

The broker previously estimated 3,071 tokens for a prompt that the model counted as 2,047. SwiftLM now checks the rendered token count before generation. MTP generated one token for that prompt and rejected prompts of 2,048 and 2,049 tokens. The token count endpoint reported all three lengths.

### Decision 3.0 reservations

At `0c00e6f`, the broker reserved memory for the whole prompt and the largest set of buffers that Metal can retain between attention computations. The four-layer FP32 Qwen3.5 fixture had two consecutive recurrent layers followed by two full-attention layers. Each row used one fresh host and one choice question. The estimate uses the context limit. The error compares the reservation with the measured MLX peak for the actual prompt.

| Context limit | Prompt tokens | Query window | Estimated bytes | Peak MLX bytes | Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 320 | 290 | 1 | 8,927,365 | 6,858,552 | 30.2% |
| 320 | 290 | 512 | 19,692,101 | 13,613,028 | 44.7% |
| 1,024 | 980 | 1 | 24,908,869 | 19,856,360 | 25.4% |
| 1,024 | 980 | 512 | 42,699,845 | 24,472,404 | 74.5% |
| 2,048 | 2,010 | 4 | 48,360,517 | 38,810,592 | 24.6% |
| 4,096 | 4,030 | 512 | 164,240,453 | 133,863,948 | 22.7% |

The first estimate for the 2,048-token context omitted overlapping projections and reserved 7,494,725 bytes. The highest observed peak across the original run and retries was 45,366,240 bytes. The revised estimate covered that peak and all six fresh-host measurements.

### Concurrent requests

An isolated broker and a two-layer Qwen2 fixture used eight generation slots. Each buffered request included 23 prompt tokens, a unique cache salt and 128 output tokens. The client ran one warmup and five timed batches per concurrency level. The eight-request case included three additional runs with the same warmup and repetition counts.

| Concurrent requests | Timed batches | Aggregate output tokens per second |
| ---: | ---: | ---: |
| 1 | 5 | 829 |
| 2 | 5 | 1,070 |
| 4 | 5 | 1,880 |
| 8 | 20 | 1,955 |

The client divided total output tokens by total batch time, including local HTTP and excluding model loading and warmups. All timed requests reported zero cached tokens. The shared HTTP session lost a connection during repeated eight-request batches. After the model host created a separate session with enough connections for its slots, the broker completed all 234 requests including warmups. The synthetic model does not predict trained model throughput.

### Standalone oMLX comparison

The LMD Debug build with the benchmark changes in `fa1a3f0` and standalone oMLX 0.8.6rc1 used the same two-layer Qwen2 safetensors fixture on an M5 Max with 128 GiB of memory. The checkpoint SHA-256 was `ba3a3bb3cf78bb0066ba4f1ed1c13b8564dd2989e416e23c61ae382bcb2a6a98`. Both servers allowed eight requests at once. The benchmark used the prompt “Write A.”, temperature zero, top-p 1, top-k 0, seed 42, thinking off and `ignore_eos` on.

At each concurrency level, one warmup batch preceded five measured batches. All 75 pairs matched on the 36-token prompt count, 128-token completion count and response text. The client measured latency through the final stream event and divided output tokens by elapsed batch time including the gaps between measured batches.

| Engine | Concurrent requests | Median latency (ms) | 95th percentile (ms) | Median time to first text (ms) | Aggregate output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| LMD | 1 | 157.4 | 173.0 | 8.2 | 852 |
| oMLX | 1 | 87.8 | 105.6 | 9.4 | 1,443 |
| LMD | 2 | 231.4 | 426.2 | 17.1 | 931 |
| oMLX | 2 | 68.5 | 90.3 | 13.0 | 3,509 |
| LMD | 4 | 606.9 | 1,482.5 | 43.0 | 676 |
| oMLX | 4 | 68.1 | 72.6 | 14.5 | 7,312 |
| LMD | 8 | 475.0 | 535.0 | 46.5 | 2,045 |
| oMLX | 8 | 102.1 | 220.8 | 25.2 | 7,779 |

LMD reused 35 prompt tokens on every measured request. oMLX reused zero. The measurements do not isolate prompt processing speed or establish throughput for trained models. Each trial collected only one to four host sensor samples, too few for a sustained power comparison. Splash 1.8.0 rejected the Qwen2 architecture during model validation.

### Trained 8-bit comparison

LMD Debug with SwiftLM Release and standalone oMLX 0.8.6rc1 ran the Qwen3.5 0.8B 8-bit checkpoint at `87e768f` on an M5 Max with 40 GPU cores, 128 GiB of memory and macOS 27.3. LMD used `6807947` for the 1,024-token input and `35d8112` for the longer inputs. Each engine used one client, identical prompts, temperature zero, top-p 1, top-k 0, seed 42 and thinking off. LMD used normalized greedy selection, one text slot, 512-token prefill steps and 512 context positions beyond the input length.

Neither request set `ignore_eos`. In a separate trial with that option, oMLX selected an end token and continued generating after it. SwiftLM excluded the token before selection. That trial used a shorter requested answer and does not appear in this comparison.

Each combination used one warmup and five measured replies. All 30 pairs matched on decoded text, prompt count and completion count. Neither engine reused prompt tokens. The workload monitor sampled compiler processes and production inference every 100 ms. The comparison excludes trials with concurrent work or gaps over 300 ms.

| Engine | Input tokens | Output tokens | Median (ms) | p95 (ms) | Median to first text (ms) | Output tokens/s | Host power (W) | GPU peak (°C) | Sensor samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LMD | 1,024 | 128 | 472.2 | 535.0 | 98.1 | 264.0 | 54.6 | 69.8 | 3 |
| oMLX | 1,024 | 128 | 408.6 | 466.8 | 54.6 | 303.5 | 58.6 | 75.1 | 3 |
| LMD | 1,024 | 512 | 1682.4 | 1815.6 | 107.4 | 298.5 | 125.5 | 81.1 | 9 |
| oMLX | 1,024 | 512 | 1420.4 | 1786.5 | 53.8 | 330.9 | 124.4 | 83.3 | 8 |
| LMD | 4,096 | 128 | 757.4 | 786.1 | 369.4 | 169.1 | 62.8 | 75.8 | 4 |
| oMLX | 4,096 | 128 | 522.0 | 553.2 | 172.8 | 244.4 | 58.5 | 76.9 | 3 |
| LMD | 4,096 | 512 | 1984.1 | 2127.1 | 417.1 | 252.9 | 108.9 | 79.6 | 10 |
| oMLX | 4,096 | 512 | 1731.7 | 1782.5 | 184.7 | 303.2 | 120.8 | 83.8 | 9 |
| LMD | 8,192 | 128 | 1182.7 | 1205.3 | 740.2 | 108.3 | 109.5 | 78.1 | 6 |
| oMLX | 8,192 | 128 | 789.7 | 824.4 | 360.0 | 162.8 | 90.4 | 86.8 | 4 |
| LMD | 8,192 | 512 | 2752.0 | 2896.6 | 831.7 | 189.9 | 104.3 | 81.2 | 13 |
| oMLX | 8,192 | 512 | 2311.2 | 3000.6 | 418.6 | 207.5 | 112.5 | 88.9 | 12 |

Throughput includes gaps between batches. Power measures the entire Mac and weights readings by duration. macOS reported nominal thermal conditions throughout these short trials. Across both output lengths and all three prompt lengths, the sampled process footprint peaked at 2.48 GiB for SwiftLM and 3.19 GiB for oMLX. Process counters exclude the broker and model host.

Splash 1.8.0 rejected the Qwen3.5 0.8B Q4_K_M checkpoint during architecture validation. The large-model restriction defers performance measurements on the supported checkpoints.

### Cold prompt comparison

LMD Debug at `109ce31` and oMLX 0.8.6rc1 ran the same FP16 fixture and sampling settings on the M5 Max. Each system prompt repeated the letter A before “Write A.” The user message was empty. Each engine ran one warmup and five measured batches for every combination of 1,024, 4,096, 8,192, 32,768, 65,536 and 131,072 prompt tokens, one to eight concurrent requests in powers of two, and 128 or 512 output tokens. The benchmark excluded trials when it detected competing inference or compilation or a gap over 300 ms in workload monitoring.

Both engines reported the expected token counts and zero cached prompt tokens for all 900 measured request pairs. Decoded text matched for all 150 pairs at 1,024 tokens and differed for all 750 pairs at longer lengths. The text comparison cannot distinguish token IDs that decode to the same bytes.

At 4,096 tokens, the fourth prediction gave token 195 a score of 0.39916992 and token 119 a score of 0.39770508. SwiftLM chose 195. After oMLX subtracted the log of the sum of the exponentials in FP16, both scores rounded to -5.2773438 and oMLX chose 119. The same calculation in FP32 selected token 195.

With `normalize_greedy`, all 900 request pairs matched oMLX on decoded text and token counts. LMD ran the single-request trials at `d995778`, paired requests at `fff2868` and `04c4f83`, and groups of four and eight at `5d62aa7`. The comparison reused the original oMLX trials. The later LMD builds include the batched attention optimization. The latency differences do not isolate normalization.

The table compares 131,072-token prompts with 512 output tokens per request. The power and memory readings cover the entire Mac. macOS reported fair thermal conditions during the normalized LMD trial with four concurrent requests and nominal conditions for the other rows.

| Engine | Requests at once | Median latency (ms) | 95th percentile (ms) | Median time to first text (ms) | Output tokens/s | Mean power (W) | Peak RAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LMD raw | 1 | 4615.4 | 4915.6 | 3324.5 | 109.5 | 45.4 | 75.4 |
| LMD normalized | 1 | 4607.9 | 4692.8 | 3336.4 | 111.5 | 54.5 | 78.2 |
| oMLX | 1 | 4207.6 | 4260.5 | 3747.1 | 121.8 | 55.5 | 77.3 |
| LMD raw | 2 | 33878.3 | 35914.4 | 20282.3 | 30.1 | 25.6 | 80.2 |
| LMD normalized | 2 | 7379.1 | 7576.1 | 4715.6 | 139.4 | 52.8 | 82.4 |
| oMLX | 2 | 7385.9 | 7588.6 | 5037.9 | 136.3 | 64.7 | 95.5 |
| LMD raw | 4 | 35685.9 | 36164.6 | 20189.0 | 57.4 | 45.9 | 87.5 |
| LMD normalized | 4 | 11295.0 | 11418.4 | 7363.7 | 181.1 | 65.6 | 88.8 |
| oMLX | 4 | 10572.8 | 10723.1 | 9557.1 | 192.9 | 70.8 | 97.4 |
| LMD raw | 8 | 51429.7 | 53813.7 | 33223.2 | 80.8 | 34.1 | 98.2 |
| LMD normalized | 8 | 25414.5 | 27700.0 | 19533.7 | 157.0 | 61.4 | 98.6 |
| oMLX | 8 | 17844.0 | 18180.2 | 16018.4 | 230.2 | 80.4 | 99.9 |

### Attention masks in concurrent requests

SwiftLM at LMD `fff2868` uses MLX `arange` for batched attention positions. The previous code constructed a Swift range and copied its elements into an MLX array. A standalone probe linked the release MLX objects from the SwiftLM build. It checked every index before alternating the two methods for 21 trials at each length. At 131,072 positions the median time through evaluation fell from 6.686 ms to 0.561 ms. At 128 positions it rose from 0.010 ms to 0.197 ms.

The broker comparison used the cold Qwen2 prompts with two concurrent requests and 128 output tokens. Both Debug builds used release SwiftLM binaries. All 60 pairs matched on decoded text, prompt and completion counts, and zero cached tokens. The comparison includes the decoder and cache changes between `109ce31` and `fff2868`. Both runs used raw greedy scores.

| Prompt tokens | Previous median (ms) | New median (ms) | Previous p95 (ms) | New p95 (ms) | Previous tokens/s | New tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 305.2 | 256.5 | 319.8 | 273.7 | 838.0 | 978.9 |
| 4,096 | 435.3 | 332.3 | 550.2 | 359.9 | 574.2 | 750.0 |
| 8,192 | 794.0 | 381.7 | 844.4 | 509.2 | 320.6 | 635.8 |
| 32,768 | 3538.8 | 969.8 | 3645.0 | 1089.3 | 73.2 | 257.2 |
| 65,536 | 8998.6 | 2017.4 | 9517.2 | 2140.0 | 29.1 | 128.8 |
| 131,072 | 25031.6 | 4821.2 | 25742.8 | 4931.4 | 10.2 | 52.8 |

### Neural Engine execution

SwiftLM exported a 256-token Core ML prompt encoder for a synthetic two-layer Qwen2 checkpoint with 512 hidden units and eight attention heads. On the M5 Max, Core ML preferred the Neural Engine for 56 operations and the CPU for 35. It did not report a preference for 80 operations.

Instruments recorded hardware activity during 80 predictions after three warmups. The probe timed the prediction loop. The table counts complete Neural Engine prediction intervals within that loop, using the trace’s full precision start time. It excludes loading and compilation.

| Core ML compute units | Neural Engine prediction intervals |
| --- | ---: |
| CPU and Neural Engine | 224 |
| CPU only | 0 |

Core ML assigned 81 layer records to `ANE_RUNTIME` in the probe’s execution schedule. The compiler reported two failures before the loop began. The Neural Engine recorded 4.646 milliseconds of prediction activity inside the loop. Hardware events omit the process ID and model. The control run and timing support mixed execution without identifying which layers ran on the Neural Engine. Concurrent compilation prevents a latency comparison from these traces.

SwiftLM at `7815126` exported two synthetic Qwen2 models. Each device selection ran in a separate process. The probe verified identical model and input checksums, timed the first prediction separately, ran three warmups and measured 12 seconds of predictions. The workload monitor did not detect competing builds or production inference.

| Width | Layers | Prefix tokens | Core ML selection | Calls | First (ms) | Median (ms) | p95 (ms) | Relative error | Peak process MiB | Mac power (W) | Peak GPU °C |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 256 | CPU | 10,783 | 2.884 | 1.087 | 1.250 | Reference | 14.69 | 60.22 | 65.8 |
| 512 | 2 | 256 | CPU and GPU | 24,374 | 834.905 | 0.468 | 0.584 | 0.52% | 159.42 | 75.99 | 74.8 |
| 512 | 2 | 256 | CPU and Neural Engine | 5,494 | 3.317 | 1.964 | 3.252 | 1.15% | 32.75 | 52.92 | 70.5 |
| 768 | 4 | 512 | CPU | 1,044 | 16.120 | 11.398 | 12.432 | Reference | 35.63 | 61.15 | 75.3 |
| 768 | 4 | 512 | CPU and GPU | 7,826 | 288.253 | 1.478 | 1.867 | 0.81% | 250.49 | 109.64 | 96.1 |
| 768 | 4 | 512 | CPU and Neural Engine | 523 | 27.500 | 22.360 | 26.366 | 1.61% | 108.86 | 55.15 | 76.3 |

Relative error divides the Euclidean distance from the CPU cache by the length of that cache vector. Process memory includes model loading and predictions. The power sensor measures the whole Mac. Core ML can also use the CPU in either accelerator mode. The 512-token compute plan preferred the Neural Engine for 134 operations.

### Request priority

At `b1b4233`, the queue test filled both suspension slots and advanced the admission clock by ten seconds. A background request became eligible for promotion exactly at its deadline. The router rejected it and admitted the next eligible foreground request before the delayed timer fired.

At `4a9a817`, an isolated `Interactive` broker ran Qwen3.5 0.8B Q4_K_M and the Moonlight556 draft with one slot, a 2,048-token context and 16-token prompt chunks. LMD Debug used SwiftLM Release. The client used seed 37, temperature 0.85, top-p 0.9 and top-k 20. Every interrupted request matched its uninterrupted reply text, completion count, accepted and proposed token counts and verification cycles. Times start at the first submission in each run.

- A foreground request finished in 260 ms. The background request finished processing its 1,055-token prompt at 664 ms.
- During generation, the foreground request finished 16 tokens at 562 ms, the normal request finished 64 tokens at 1,741 ms and the background request finished 128 tokens at 4,365 ms.
- The client closed the background stream while a foreground request was generating text. Both the active and subsequent 64-token foreground replies matched the control.

At `3c5d3b7`, the broker still counted the disconnected request after both foreground replies. SwiftLM reported six background tokens in that trial. At `4a9a817`, both HTTP handlers monitor the connection while the producer waits. The first status check after disconnect showed only the foreground request at both services. SwiftLM counted one background token.

The broker also handled one complete stream and one client disconnect each for Chat Completions, Completions, Anthropic Messages and Responses. Each complete stream reported 12 tokens and one end event. After each interrupted stream, the first status check showed an increment in the cancellation count and zero active requests.

SwiftLM waits for the producer to stop before releasing its permit. Unit tests canceled the producer during verification and while it waited to begin another block. The load estimate reserves two suspended requests, including the target and draft caches, captured layer outputs, token IDs and masks. With 250-token prompt chunks, a 509-token prompt can allocate 756 target cache rows. The 512-token context estimate reserves 767 rows per request.

The broker uses monotonic time for queue deadlines and cooldowns. Router tests delayed timeout callbacks until a slot or memory became available. Expired requests yielded the slot and could not start another load. Other tests canceled an admission during memory reclamation, paused admissions under hard power throttling and checked overlapping 50 GB reservations against 80 GB of available memory.

An isolated Debug broker ran a synthetic Qwen2 model with one generation slot, a 512-token context and preemption enabled. Each request started after the preceding request emitted text. Times use the first submission as the origin. Every reply matched the token IDs and usage counts of its uninterrupted reference.

| Request priority | Output tokens | Completion with two requests | Completion with three requests |
| --- | ---: | ---: | ---: |
| Foreground | 16 | 36 ms | 49 ms |
| Normal | 224 | Not in this run | 262 ms |
| Background | 448 | 520 ms | 750 ms |

At `d995778`, a 35-second test kept two foreground streams active against one normal and one background request. Each request generated 448 tokens. All 54 replies matched the token IDs and usage of isolated references. The client observed 22,770 foreground tokens, three normal tokens and three background tokens during contention. The longest gaps between progress events were 20.006 seconds for normal and 20.004 seconds for background. Both requests finished after the client stopped submitting foreground work.

The normal and background streams each encoded the character é as two tokens. SwiftLM buffered the first byte until it could emit the entire character. A second 35-second run used the same weights and remapped these two token IDs to single-byte ASCII characters. All three priority references kept the same 448 token IDs. All 58 concurrent requests matched their references. The longest interval between generation updates was 10.003 seconds for each lower priority. Foreground requests generated 24,396 tokens during contention. Normal and background requests each generated three.

At `fb01c5f`, the isolated broker ran the ASCII fixture for 30 minutes with one generation slot. Before the HTTP fix, two attempts stopped after 293 and 87 completed requests. CFNetwork reused connections that Hummingbird was closing. The broker now sends `Connection: close` on responses that use disconnect monitoring. The test client reads through the end of each response and verifies that header.

All 2,849 requests matched their uninterrupted reference token IDs and usage. The client stopped submitting foreground requests at 30 minutes. All four remaining requests finished within another 1.553 seconds. The table excludes this final interval from token counts and gaps.

| Priority | Verified replies | Tokens during contention | Longest progress gap (ms) |
| --- | ---: | ---: | ---: |
| Foreground | 2,847 | 1,274,933 | 973.6 |
| Normal | 1 | 179 | 10,019.8 |
| Background | 1 | 179 | 10,024.6 |

Foreground requests that started and finished during contention had a median latency of 1,302 ms and a 95th percentile of 1,370 ms. Normal and background requests each finished after foreground submissions stopped.

### Sustained DFlash contention

All four clients generated tokens in every minute of a 30-minute run at `421271a`. Both lower priorities finished after the two foreground clients stopped submitting requests. All 440 replies matched the UTF-8 text, token counts, proposals, acceptances and verification cycles of their uninterrupted references. The last four requests finished within another 22.52 seconds.

LMD Debug ran SwiftLM Release on an M5 Max with 128 GiB of memory. The isolated `Interactive` broker ran the Qwen3.5 0.8B Q4_K_M text model and Moonlight556 draft with one generation slot, preemption, a 4,608-token context and 512-token prompt chunks. Each client requested a story at temperature 0.85, top-p 0.9, top-k 20 and seed 37. Every request used a fresh cache salt, disabled thinking and suppressed end tokens.

The interval began with the first foreground text event. Each client submitted another request after each completion until the interval ended. Token counts and gaps use generation progress events inside the interval. Gaps include both edges of the interval and time between requests from the same client.

| Client | Prompt tokens | Requested output | Replies finished in 30 minutes | Tokens in 30 minutes | Tokens per minute | Longest gap (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Background | 4,096 | 512 | 0 | 206 | 5 to 8 | 10.48 |
| Normal | 4,095 | 512 | 0 | 207 | 5 to 9 | 10.56 |
| Foreground 1 | 4,095 | 128 | 218 | 27,903 | 721 to 1,152 | 9.77 |
| Foreground 2 | 4,095 | 128 | 218 | 27,904 | 709 to 1,126 | 13.87 |

Aggregate throughput was 31.23 output tokens per second. The 435 foreground requests that started and finished inside the interval had a median latency of 7.971 seconds and a 95th percentile of 10.357 seconds. The MLX allocator peaked at 3,690,581,940 bytes against a reservation of 4,264,411,738 bytes.

The Swift client sampled the shared Mac once per second. Median system power was 82.8 W. The highest mean across seven GPU temperature sensors was 93.1 °C. macOS reported nominal thermal state for 42 samples and fair for 1,758. One-minute system load had a median of 15.7 and a 95th percentile of 66.2. These readings include all processes.

### Suspension during ordinary text decoding

A request for token log probabilities bypasses continuous batching. With one generation slot at `43d253e`, the background request finished before the foreground request could emit text. At `7a65fc3`, an ordinary text generator checks its permit before requesting the next token. While the generator waits, a higher-priority request can use the model. Cancellation ends the wait and the server waits for the generator to finish before releasing the slot.

The isolated broker repeated the ASCII fixture test with log probabilities, a 512-token context, one generation slot and preemption enabled. Two foreground clients competed with one normal and one background request for 35 seconds. All 85 replies matched the 448 token IDs and usage of their uninterrupted references. The final requests finished 1.808 seconds after foreground submissions ended.

| Priority | Verified replies | Tokens during contention | Longest progress gap (ms) |
| --- | ---: | ---: | ---: |
| Foreground | 83 | 36,445 | 531.6 |
| Normal | 1 | 3 | 10,002.5 |
| Background | 1 | 3 | 10,001.6 |

A separate client disconnected the background stream after receiving the first foreground text. The foreground reply and a subsequent background request each matched all 448 reference tokens and usage counts. The broker reported two active requests before cancellation and zero after the retry.

Before the launchd templates switched to `Interactive`, two longer runs with the isolated launchd job’s `Background` setting stopped making progress. The 30-minute run stalled after 61 replies. A 90-second retry stalled after 223 replies. SwiftLM accepted new TCP connections but did not return HTTP responses on either run. During the second stall, the broker reported one foreground request at 312 tokens, another in prefill and two lower priorities at 18 tokens each. SwiftLM also stopped answering the static model listing, which does not use a generation permit.

With only the temporary test job’s process type set to `Interactive`, a two-minute run verified 964 replies. The longest progress gaps were 10,001.2 ms for normal priority and 10,000.5 ms for background priority. This run does not identify the cause of the stalls.

At `125c9c4`, the temporary `Interactive` job completed 30 minutes with the same ASCII fixture and token log probabilities. All 14,416 replies matched their uninterrupted token IDs and usage. Both lower priorities made progress throughout contention. The final four requests finished within 368 milliseconds after foreground submissions ended.

| Priority | Verified replies | Tokens during contention | Longest progress gap (ms) |
| --- | ---: | ---: | ---: |
| Foreground | 14,414 | 6,456,922 | 723.8 |
| Normal | 1 | 179 | 10,003.7 |
| Background | 1 | 179 | 10,004.4 |

For the 14,411 foreground requests that started and finished during contention, median latency was 245 milliseconds and p95 was 272 milliseconds. Median chip power was 33.4 W and the highest sampled GPU temperature was 88.6 °C. The process reported a peak footprint of 170,476,312 bytes. One of 58 samples detected concurrent production inference on the same Mac. The workload and launchd process type differ from the earlier batched run.

### Suspension during prompt processing

With SwiftLM patch `0068`, ordinary text requests can pause between prompt chunks. The isolated `Interactive` broker used one slot, a 512-token context and two tokens per chunk. Chat Completions requested log probabilities to exercise ordinary generation. Foreground decoding began after the background request processed 12 of 459 prompt tokens. In a second trial the client canceled the background stream at 16 prompt tokens. The resumed request and the retry each matched all 24 reference token IDs and usage counts.

At `0c3f91d`, Chat Completions and Completions reported the selected cache policy during prompt processing and streaming. The tests covered affine 4-bit, a request override to 8-bit, INT8 and TurboQuant at 2.5 bits. The short TurboQuant request checked policy selection before the compression threshold.

Two foreground clients then submitted short prompts for 65 seconds. The normal and background clients had processed 8 and 10 tokens of their respective 459-token prompts when contention began. All four clients requested 32 output tokens with log probabilities. All 3,288 replies matched their uninterrupted prompt progress, token IDs and usage. The table counts tokens only during contention and includes replies that finished within the next 967.4 milliseconds.

| Priority | Verified replies | Prompt tokens | Output tokens | Longest gap between progress events (ms) |
| --- | ---: | ---: | ---: | ---: |
| Foreground | 3,286 | 75,532 | 105,113 | 126.1 |
| Normal | 1 | 12 | 0 | 10,001.1 |
| Background | 1 | 12 | 0 | 10,004.5 |

The lower priorities each processed six more prompt chunks before foreground submissions stopped. Neither emitted text during contention. For the 3,283 foreground requests that started and finished within the interval, median completion latency was 35 milliseconds and p95 was 48 milliseconds.

With 128-token chunks, the normal and background requests had both processed 448 of 459 tokens when the 65-second interval began. All 5,006 replies matched their references. The first normal request produced text 14.1 seconds after submission and finished during contention. The background request produced text after 20.0 seconds. The final requests finished within another 42.7 milliseconds after foreground submissions stopped.

| Priority | Verified replies | Prompt tokens | Output tokens | Longest gap between progress events (ms) |
| --- | ---: | ---: | ---: | ---: |
| Foreground | 5,003 | 115,023 | 160,036 | 63.1 |
| Normal | 2 | 11 | 32 | 10,002.3 |
| Background | 1 | 11 | 6 | 10,003.5 |

The 5,000 foreground requests that started and finished during this interval had a median completion latency of 24 milliseconds and a p95 of 30 milliseconds. The initial prompt positions differed between the two runs.

### Constrained generation

The guided decoder releases model access before it waits for its next token. It retains the grammar, cache, sampler and final row of scores. After a wait, the decoder rejects a replacement model before sampling or reusing the original cache. Tests at `8863c19` covered resumption with buffered and streamed output and cancellation during a buffered response.

At `125c9c4`, the isolated broker used one generation slot and a `Background` job. The background request had to generate 448 copies of the letter B. After the first background text arrived, a foreground request generated 16 copies of the letter A. The foreground response finished 42.1 milliseconds after the first background text. The background response finished 805.0 milliseconds after that first text. Both outputs and usage counts matched their uninterrupted references.

### Local TCP Ring

On the Debug build at `2c76306`, two and three local workers ran a four-layer synthetic Llama on CPU and Metal. Each run used a 20-token prompt. All eight combinations of device, worker count and decode location matched all 12 single-worker greedy tokens. Each nonfinal rank sent 2,032 bytes for distributed decoding or 1,284 bytes for prompt processing alone. Local decoding restored 5,120 bytes of attention state. A stop on the first prediction skipped that transfer. All 24 first-step logits matched the single-worker results within 0.00001 on both devices.

For a two-layer synthetic Qwen2 checkpoint, the planner accepted worker budgets of 111,104 and 111,232 bytes. Reducing the first budget by one byte failed placement. The two-worker local and TCP Ring runs matched all 288 first-step scores and all 12 greedy tokens from the single-worker run on each device. Local decoding restored 768 bytes of cache. The first rank sent 388 bytes with transfer and 1,840 bytes without transfer.

### Persistent workers

The four-layer Qwen2 fixture used seven prompts in three batches. On CPU and Metal, each two-worker and three-worker configuration used local processes, SSH loopback and TCP Ring. The SSH cases used one SSH worker with the isolated binary. All 84 responses matched eight greedy token IDs from individual cold runs. All ranks agreed on the reused lengths of 0, 5, 3, 0, 6, 7 and 7 tokens.

A second four-layer fixture used dense Qwen3 with a hidden width of 64 and four attention heads of width 32. The CPU and Metal runs repeated the same seven prompts and all six worker configurations. All 84 replies matched the corresponding single-worker token IDs. The CPU tests also compared the partition scores with MLXLLM for floating-point and four-bit affine projections after prompt edits and exact replay.

With two local workers on CPU, interrupting the coordinator while it waited for input, read a partial line or waited for a slow output reader took 118, 125 and 123 ms respectively. Each process returned status 130 for the requested interrupt.

An isolated XPC broker repeated the seven prompts with two workers on local CPU, Metal with one SSH worker and Metal over TCP Ring. All 21 replies matched the single-worker token IDs and reused the expected prefixes. Both HTTP load routes rejected the cluster settings. The HTTP model listing omitted the private launch configuration.

The CLI canceled a pending load while an SSH peer withheld its readiness message. The broker removed the pending entry and the peer exited. Terminating a worker stopped the other rank and coordinator. A later generation request started fresh workers. Separate tests interrupted the CLI and ended it abruptly during active generation. Both retries returned the same 512 token IDs.

At token eight, CPU and Metal selected different tokens in both single-worker and distributed runs. When the CPU processed the prefix again, IDs 85 and 117 both scored 0.41796875. Metal scored ID 117 about 0.00049 higher than ID 85.

### Qwen3.5 hybrid partitions

At `7342008`, the single-worker reference and the two- and three-worker TCP Ring runs used an 8-bit Qwen3.5 0.8B checkpoint. Each worker retained two prompt histories. Both worker counts matched all 18 eight-token replies, prefix lengths and transfer sizes. The synthetic CPU and Metal runs matched all 72 replies.

For the five-token regression prompt, Metal gave tokens 16 and 760 equal scores of 15 at prediction six. Processing the last prompt token alone increased the score for token 760 to 15.0625, even without a cache. Using paired projection rows for the last token and saving only its own state reproduced every score in ten prompt splits and replay cases on one and two workers.

At `fb474cf`, workers ran the text layers of dense Qwen3.5 checkpoints. Each recurrent layer saved the convolution history and FP32 state matrix before and after the last prompt token. Workers with only full attention used the same prefix length as workers with recurrent layers. An earlier prompt edit required full recomputation.

The CPU tests compared each score with the complete MLXLLM model after a prompt and two decode steps. Floating-point and affine 4-bit weights matched within 0.0001. The isolated CLI and XPC runs compared eight greedy token IDs per reply with cold single-worker references. The seven prompts included repeats, extensions, an edit at the last token and an earlier edit. All 147 replies matched.

| Model | Device | Workers | Transports | Replies | Reused tokens in prompt order |
| --- | --- | --- | --- | ---: | --- |
| Four-layer F32 fixture | CPU and Metal | 2 and 3 | Local, SSH loopback and TCP Ring | 84 | 0, 5, 0, 0, 6, 7, 7 |
| Qwen3.5 0.8B 8-bit | Metal | 2 and 3 | Local, SSH loopback and TCP Ring | 42 | 0, 4, 0, 0, 5, 6, 6 |
| Qwen3.5 0.8B 8-bit through XPC | Metal | 3 | Local, SSH loopback and TCP Ring | 21 | 0, 4, 0, 0, 5, 6, 6 |

A separate Chat Completions request asked for the capital of France in one word. SwiftLM returned Paris, token 57590. With the same 24 input tokens and the explicit end-of-turn token 248046, a single Metal worker, two workers with SSH loopback and three workers over TCP Ring all matched. The Ring run restored 19,832,832 bytes for local decoding. Three CPU workers also matched at `9ed0ee7`.

The four-layer fixture transferred 22,528 bytes for a six-token prompt. The local decoder accepted a 908,320-byte budget and rejected 908,319 bytes. The budget includes one tied embedding, two growing attention caches, two recurrent states and the temporary restore buffers. The three-rank collective test also verified all five sums on each rank.

### Worker memory at startup

The 24-layer checkpoint uses 799,885,504 bytes of text weights on one worker. When separate workers own the first and last layers, each needs the 270,172,160-byte embedding. At `fb474cf`, a three-worker Metal run over TCP Ring reserved 1,521,110,720 bytes with a 128-token context.

The table sums resident bytes for the coordinator and its three workers at the same points in separate runs. Each worker initially kept a reference to the entire mapped shard. At `fb474cf`, each worker evaluates its assigned weights before reporting readiness.

| Revision | Before the first prompt | After the first reply |
| --- | ---: | ---: |
| `9ed0ee7` | 3,542,073,344 | 1,451,360,256 |
| `fb474cf` | 1,450,115,072 | 1,493,663,744 |

Several processes can count the same mapped pages. The sums measure resident memory at those points and cannot establish a physical RAM reduction or a peak during loading. The ownership test verified that the checkpoint data could deallocate before the first prompt.

### Cluster memory during loading and inference

At `fb474cf`, three local Metal workers over TCP Ring used up to 2,162,593,560 bytes of combined process footprint during the first reply. This exceeded the original reservation despite the lower resident memory readings. The workers now clear unused allocation buffers after loading. The broker reserves runtime memory for each local worker, TCP Ring communication buffers and overlapping projection outputs from earlier layers on each Metal worker.

The four-layer fixture measured up to 14.27 MiB of footprint per CPU worker and 150.72 MiB per Metal worker on this M5 Max. The estimates use 16 MiB and 160 MiB respectively. TCP Ring allocates two 8 MiB buffers per direction on each rank. The measured three-worker increase over local processes was about 96 MiB on both devices.

At `1ff3ec9`, a native probe sampled the coordinator and its workers with `proc_pid_rusage` while polling for replies at five-millisecond intervals. Each run started new processes for Qwen3.5 0.8B 8-bit with a 128-token context. The probe excluded the broker and model host. Loading ended when the coordinator reported readiness. The first reply included Metal initialization. In every run, the largest sum of simultaneous footprint samples matched the sum of the individual lifetime peaks at completion.

The table reports the highest observed footprint in each phase across 13 runs. The margin divides the reservation minus the larger peak by that peak. Each 24-token run returned Paris. Each 120-token run matched the eight output IDs from a single worker.

| Workers | Transport | Prompt tokens | Runs | Reserved bytes | Loading peak | First reply peak | Margin |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Local | 120 | 1 | 1,458,096,832 | 1,146,505,184 | 1,292,044,256 | 12.85% |
| 2 | Local | 120 | 1 | 2,000,235,720 | 1,427,540,824 | 1,893,649,408 | 5.63% |
| 2 | TCP Ring | 120 | 1 | 1,994,403,008 | 1,495,010,112 | 1,945,390,128 | 2.52% |
| 3 | Local | 120 | 2 | 2,247,162,232 | 1,403,735,496 | 2,099,892,040 | 7.01% |
| 3 | TCP Ring | 120 | 5 | 2,203,864,768 | 1,504,857,616 | 2,196,279,136 | 0.35% |
| 3 | TCP Ring | 24 | 3 | 2,203,864,768 | 1,504,890,360 | 2,007,027,360 | 9.81% |

### Worker timing and rebalancing

At `08d6fec`, the Debug CLI used the four-layer Qwen3 fixture with two or three workers on one M5 Max. Each run submitted seven prompts in three batches over local processes, SSH loopback or TCP Ring. Each request generated eight tokens. All 168 replies before and after planning matched the cold single-worker references for the same device. All hosts reused the expected prompt prefixes. Three additional runs through the isolated XPC broker matched all 21 replies.

The planner used 49 decode steps from seven requests for each placement. The median planning time across 12 placements was 0.089 ms. Ten placements kept the original layer counts. On Metal, TCP Ring changed from 2/1/1 layers to 1/2/1 and SSH changed to 1/1/2. A separate TCP Ring run restored 6,144 bytes of attention state before seven local decode steps. The planner rejected that report because the prompt workers did not decode any tokens.

The timing test kept three workers running for one warmup and five measured passes per configuration. Each pass timed the three batches from writing each request to reading its complete reply. Worker startup and model loading preceded the measurements. Each pass generated 56 tokens. The table reports the median and nearest-rank p95 of the five pass durations and aggregate output tokens per second. The second series reversed the order of the two placements for each transport.

| Device | Transport | Layers | Series | Median (ms) | p95 (ms) | Tokens/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| CPU | Local | 2/1/1 | 1 | 191.0 | 206.6 | 289.1 |
| CPU | TCP Ring | 2/1/1 | 1 | 274.6 | 281.0 | 203.5 |
| CPU | SSH loopback | 2/1/1 | 1 | 230.9 | 235.7 | 241.5 |
| Metal | Local | 2/1/1 | 1 | 209.3 | 211.1 | 267.6 |
| Metal | TCP Ring | 2/1/1 | 1 | 318.3 | 330.8 | 175.9 |
| Metal | TCP Ring | 1/2/1 | 1 | 305.0 | 307.4 | 183.4 |
| Metal | SSH loopback | 2/1/1 | 1 | 570.0 | 605.4 | 103.8 |
| Metal | SSH loopback | 1/1/2 | 1 | 305.3 | 322.8 | 181.0 |
| Metal | SSH loopback | 2/1/1 | 2 | 325.6 | 351.5 | 171.6 |
| Metal | SSH loopback | 1/1/2 | 2 | 318.9 | 336.4 | 176.2 |
| Metal | TCP Ring | 2/1/1 | 2 | 486.0 | 664.1 | 105.7 |
| Metal | TCP Ring | 1/2/1 | 2 | 388.5 | 437.9 | 139.5 |

All 420 measured replies matched the cold output tokens. On each measured pass the workers reused 5, 5, 3, 0, 6, 7 and 7 prompt tokens. The two series varied substantially even at the same placement. These short synthetic runs do not isolate the effect of changing the layer counts.

The CPU measurements below sum each component across all three workers and all seven replies, then take the median across five passes. All values use milliseconds. The channel column includes coordinator transport and scheduling. Worker intervals overlap. The TCP Ring receive wait also includes computation on earlier ranks, so adding the columns would overstate elapsed time.

| Transport | Worker computation | JSON encoding and decoding | Channel | Activation send | Receive wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local | 261.83 | 7.00 | 3.68 | N/A | N/A |
| SSH loopback | 312.99 | 9.44 | 13.21 | N/A | N/A |
| TCP Ring | 250.61 | 3.99 | 4.54 | 9.80 | 319.79 |

The TCP Ring workers sent 16,064 activation bytes per measured pass including precision headers. Incoming byte counts matched outgoing counts on both links. On an interrupt, the coordinator exited in 52 ms while idle, 53 ms with a partial input line and 54 ms with a blocked output reader.

### Model registry comparison

The Swift factories select implementations by model type. A registration establishes which loader the factory selects. Each checkpoint still needs an inference test.

| Family | Model types and outstanding work |
| --- | --- |
| Qwen3.5, Qwen3.6 and Ornith | The published Qwen3.6 35B and Ornith 122B configurations use `qwen3_5_moe`. Catalog tests recognized Qwen3.5 dense and Ornith vision metadata and rejected incomplete towers and mismatched markers. The large-model restriction defers trained checkpoint execution. |
| Qwen3.8 | The `qwen4_exp` Flash-Next loader used the existing text decoder and a vision tower. A synthetic checkpoint counted 4 tokens for text, 10 for one image and 16 for two images. Different images changed the greedy reply. The text-only and vision loads returned the same text reply. Verify the large trained checkpoint when execution permits. |
| Flint | The broker used a synthetic text model with one global attention layer and one 16-token sliding window. The default settings, explicit sampling overrides and a 34-token prompt all produced `OK`. A one-token limit produced `O`. The broker rejected invalid temperature, top-p, top-k and output limits, an oversized prompt and an image. Verify trained output separately. |
| Inkling 2 | Nine checkpoint tests passed, including mixed-precision attention, on-demand vision loading and duplicate tensor rejection. The oMLX fused projections and mlx-lm split NVFP4 experts reproduced the original model scores on a small fixture. MLX tests also verified quantization of selected projections in layers 1 and 5 without replacing skipped layers. |
| Inkling and Bonsai vision | The catalog recognized the Inkling 2 image processor from model metadata when a separate processor file was absent. Prism tests required a compatible processor, vision component and valid Hadamard manifest. The large-model restriction defers trained Bonsai 2 and 2.5 verification. |
| Embedding and ranking | LMD selects the embedding host for ModernBERT and XLM-RoBERTa encoders and the chat host for sequence classifiers. An isolated broker returned matching single and batched 16-element embeddings for synthetic ModernBERT, ModernBERT masked language model and XLM-RoBERTa checkpoints. Both synthetic classifiers ranked the expected document first, honored `top_n` and rejected unsupported instructions. Verify trained checkpoint quality. |
| GLM-OCR | The broker read all 28 labels exactly with [GLM-OCR 4-bit](https://huggingface.co/mlx-community/GLM-OCR-4bit/tree/97f587506984cc92fa69b2694b4128e53db6b081). The 28 requests covered four image fixtures and three raster PDFs with four trials each. The first image took 3,839.5 ms. Median repeat latency across individual fixtures ranged from 107.4 to 114.8 ms for images and 402.5 to 411.1 ms for raster PDFs. Four selectable PDF controls returned the expected text. Four malformed PDFs returned HTTP 400. |
| Dense GLM-4V | The broker returned `OK` for a text request, a single image and a follow-up with 21, 27 and 56 prompt tokens respectively. It rejected video and multiple images. With a three-token prefill step, full and chunked generation both selected token 452. The largest score difference was 0.000395 on the M5 GPU, 0.000000417 with TF32 off and 0.000000477 on CPU. The fixture tested prompt processing and continuation. Verify trained checkpoints and MoE variants separately. |
| DeepSeek-OCR | The first-generation loader and image processor passed tests for the feature grid, model aliases and incompatible metadata. The broker returned `OK` with 41 prompt tokens for image-only and explicit prompts, and 14 for a custom prompt. All three generated two tokens. The broker rejected a 641-pixel-wide image, two images and a text-only request. The fixture fixes the expected answer. Verify trained recognition, local crops and quantized checkpoints separately. |
| Kimi K2 | The native Swift conversion matched [Moonshot’s tokenizer](https://huggingface.co/moonshotai/Kimi-K2-Instruct/tree/fd1984e2b7a3350dbf7305fe73a4ede25c14de50) and tiktoken 0.14.0 for 18 inputs, including two chat templates and all 256 reserved IDs. The `kimi_k2` loader uses the DeepSeek V3 decoder for converted text weights. |
| MiMo V2 | The converted `mimo_v2` loader passed synthetic attention, sink and mixed MXFP4 and affine weight checks across a sliding window. LMD tested full and sliding key and value dimensions, Metal padding and the memory for active experts. The large-model restriction defers trained inference. |
| DeepSeek V4 and V4.1 | A converted V4 Flash fixture matched all 16 reference output IDs across four-token and 129-token prompts. V4 Pro tests covered the published compression schedules, grouped projections and legacy expert layouts. V4.1 tests covered local and compressed attention, the Engram token map and tool calls. The large-model restriction defers trained inference. |
| MiniMax M3 and GLM5 Next | MiniMax M3 text matched 16 output IDs across the same prompt lengths as V4. Each vision model matched 48 reference IDs across two text controls, red and blue images and both two-image orders. Changing either color or order changed the reply. The broker counted 4, 10 and 16 input tokens for text, one image and two images. |

### Remaining implementation

| Area | Next verification or change |
| --- | --- |
| Decoding | Compare longer sampled replies across model families. |
| Storage | Compare more prompts across cache formats. Measure sustained disk use after eviction and under memory pressure. |
| Media | Verify cancellation on longer clips and transcribe simultaneous words from two voices. |
| Acceleration | Compare M5 kernels with the upstream Metal implementation. |
| Distributed inference | Measure sustained hybrid batches with larger context windows and uneven budgets. |

The project excludes physical multi-Mac tests, Thunderbolt RDMA, dual Neural Engine execution and CUDA helpers. Verification on trained large checkpoints remains deferred under the current model restriction.

## Historical model execution measurements

The following sections record the earlier inference worktree through `b6a659f`. They establish regression targets for the archive migration. They do not establish current performance or compatibility.

| Capability | What LMD implements | What remains open |
| --- | --- | --- |
| Qwen4 MoE | MLXLLM implements text decoding. MLXVLM accepts image and video inputs. Native and GGUF text checkpoints matched for both prefill and cached decoding on a synthetic two-layer model. | Verify production checkpoints and long contexts. |
| Qwen4 prompt state | A synthetic two-layer GGUF reused 31 of 32 prompt tokens from RAM and from disk after a model reload. The four-slot recurrent cache restored convolution history, recurrent state, embedding history and token IDs. At token 64, the restored tensors and continuation scores matched uninterrupted decoding byte for byte. Full prefill chose the same tokens. Its scores differed from uninterrupted decoding by at most 0.000425. | Measure trained models, different attention budgets and longer contexts. |
| DFlash2 | SwiftLM batches Qwen4 draft proposals and target verification. The broker ran a 19-token greedy request and a 27-token seeded request together on a synthetic two-layer GGUF. Both replies matched single-request decoding. Tests cover independent acceptance, rollback, stop tokens, prompt chunks and cancellation. | Verify sampled distributions and throughput on trained checkpoints. |
| DFlash2 prompt reuse | The broker restored 36 of 37 tokens from RAM and again from disk on a synthetic Qwen4 GGUF. Cold and cached runs produced identical replies, accepted two of 93 proposals and completed 32 verification cycles. Two concurrent requests with different cache salts matched individual runs. | Verify longer prompts and trained draft acceptance. |
| DFlash2 replies | Chat Completions, Messages and Responses reused 32 tokens in RAM and 96 of 101 after a model reload. Each continuation matched a cold request. A stop string and a client disconnect each left 64 reusable tokens. Tests compared the recurrent state, attention index and draft input bytes at a page boundary inside a proposal. | Verify longer sessions and naturally generated tool histories on trained models. |
| DFlash2 snapshot memory | A three-turn synthetic chat with a 96-token context retained 30,000 bytes of tensors, matching the combined prompt and history estimate. That total includes 7,712 bytes for four earlier checkpoints and 6,920 bytes for the latest reply. | Measure allocator overhead and mixed-precision targets. |
| Continuous batching | Qwen2, Qwen3 and Llama share decoding with or without a compatible draft. Qwen2.5-VL and Qwen3-VL prepare media separately and decode compatible requests together. A text completion generated 96 tokens while a Chat Completions request stopped on its first end token. SwiftLM reported a peak batch size of two. A new request can join a running batch. | Measure speculative acceptance and throughput with trained drafts. |
| Prompt reuse | SwiftLM shares blocks of 128 tokens in RAM and on disk for compatible dense prefixes. Qwen2.5-VL and Qwen3-VL can reuse matching image and video prefixes after restart. Text completions reused 252 of 253 prompt tokens from RAM and again from disk after a model reload. Changing the cache salt reduced reuse to zero. The broker inspects and clears resident caches. | Verify Qwen4 KV formats, recurrent state precision and cached state compression against [Splash settings](https://github.com/incoai/splash/blob/1.8.0/README.md#settings). Measure physical disk writes and longer sessions. |
| GGUF | LMD supports dense Qwen2, Qwen3 and Llama, Qwen3.5 dense and MoE, and Qwen4 MoE (`qwen4exp`). Seven IQ1, IQ2 and IQ3 decoders matched GGML on 917,504 synthetic values. | Add MTP and Hadamard transforms. Check [Splash model coverage](https://github.com/incoai/splash/blob/1.8.0/README.md#models) for Qwen3.6, both Qwen3.8 families, Ornith, Flint, Inkling, Bonsai and NVFP4. |
| Metal GGUF decoding | MLX decodes Q4_K, Q5_K and Q6_K blocks in batches. The Swift and Metal paths produced the same SHA-256 hash over all 419 output arrays from 151 tensors in Qwen3.5 0.8B. The arrays totaled 958,136,320 bytes. | Measure release builds and other quantization formats. |
| GGUF vision | The loader pairs Qwen3.5 and Qwen4 weights with F16, BF16 or F32 projectors. `lmd pull` downloaded [Qwen3.5 0.8B Q4_K_M and its F16 projector](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/main). Both files matched the published SHA-256 hashes. The broker identified black and white images. Language-only mode rejected images with HTTP 400 and answered a text question. | Verify trained MoE checkpoints. Add support for quantized projectors and DeepStack. |
| Apple silicon | Qwen4 gathers selected attention blocks during single-token decoding. MLX compiles DFlash2 grouped convolutions. LMD exports Core ML prefixes for compatible dense Qwen2, Qwen3 and Llama checkpoints. With a 64-token prefix, 4-bit Qwen2.5 0.5B matched MLX on two long prompts and skipped Core ML on a short prompt. The compute plan preferred the CPU for all 1,502 operations. | Verify Neural Engine execution and longer contexts. Evaluate specialized kernels. |
| Memory | The broker includes Metal buffer padding in GGUF estimates. It distinguishes fixed Qwen3.5 recurrent state from growing attention caches and includes the configured DFlash2 prompt chunks and captured features. On Qwen2.5 0.5B IQ3_XS with a 256-token window and 32-token prefill chunks, LMD estimated 1,005 MiB before the first load. MLX peaked at 993 MiB during loading and 1,428 MiB after inference. LMD reserved the measured peak for a matching reload. | Estimate temporary allocations before first inference and measure streamed experts. Verify estimates across longer sessions. |
| Vision memory | For Qwen3.5 0.8B, LMD estimated 962 MiB for text and 1,175 MiB with the F16 projector. MLX peaked at 930 MiB and 1,134 MiB respectively during loading. Image inference raised the peak to 2,667 MiB. LMD reserved that peak for the next matching load. | Estimate temporary image allocations before the first request. |

The Qwen3.5 video test timed the interval between the debug host's load start and completion. Each fresh process used the same 0.8B Q4_K_M checkpoint, F16 projector and four-frame red clip. A scalar load took 198.825 seconds. The Metal runs followed it on the same Mac. The tests did not clear the file or shader caches. Every run returned red.

The table compares three fresh processes per Metal implementation. Memory figures show medians in MiB. macOS measures the peak physical footprint over the process lifetime and the resident set after the response. The MLX allocator tracks GPU buffers separately. These measures can overlap.

| Metal output allocation | Load times in seconds | Peak physical footprint | Peak MLX allocation | Resident set after response |
| --- | --- | ---: | ---: | ---: |
| Matrix slice updates | 12.641, 7.658, 8.006 | 4,537 | 2,757 | 462 |
| Page-aligned buffers | 7.870, 7.749, 7.848 | 3,965 | 2,607 | 1,113 |

The disk cache test used a two-layer Qwen2 fixture and a 1 MiB quota. Each of 100 edits reused 326 to 328 of 342 tokens. The new snapshot files totaled 2,407,200 bytes. The cache retained at most 1,028,756 bytes on disk and reported 87,552 bytes of prompt tensors in RAM at each sample. After a restart, the last prompt reused 341 tokens. Changing only the cache salt reduced reuse to zero.

## Historical serving measurements

| Capability | What LMD implements | What remains open |
| --- | --- | --- |
| Chat APIs | The broker serves Chat Completions, Messages and Responses. SwiftLM constrains sampling with JSON schemas, choices, regular expressions and grammars. Each API streamed a required tool call using Qwen2.5 0.5B. A follow-up Responses request used the matching tool result. | Verify longer conversations. Check deferred tools, model sampling defaults and context limits against the [Splash API](https://github.com/incoai/splash/blob/1.8.0/docs/api.md). |
| Sampling | SwiftLM applies repetition penalties to the full history and presence and frequency penalties to generated tokens. A synthetic Qwen2 with a draft generated 24 tokens with `ignore_eos` and zero without it. Buffered and streaming Messages and video replies reported the exact client stop string. | Compare seeded sampling distributions with trained drafts. |
| Prompt progress | Chat Completions, text completions, Messages and Responses reported increasing prompt counts before output. The last count matched usage. A synthetic Qwen4 video request reported 158 and then 159 prompt tokens before generating four tokens. | Verify progress for longer multimodal inputs. |
| Reasoning counts | With a synthetic template and a 12-token limit, Chat Completions, Messages and Responses reported 12 reasoning tokens when thinking started in the prompt and zero when disabled. Buffered replies, streams and saved benchmarks agreed. DFlash2 counts the target's committed token IDs. A synthetic model generated four token IDs for `AéB`. Chat Completions counted three through the stop string `é` and Messages counted four through `éB`. Both returned `A` with thinking off. | Verify more model-specific delimiters. |
| Request timings | SwiftLM reports prompt and generation times in buffered replies and final stream events. Chat and text streams included counts with usage disabled. Messages and Responses preserved them, including completed and incomplete Responses. Four benchmark results preserved both server and client measurements. Six synthetic DFlash2 replies each reported 30 proposals and zero acceptances. | Compare [Splash timing rules](https://github.com/incoai/splash/blob/1.8.0/docs/api.md#output-limits-and-streaming) for multi-token speculative cycles, client stop strings and tools. Verify draft totals with thinking limits. Add equivalent timing reports for video. |
| Cache diagnostics | All four APIs distinguished a cold request from a RAM hit and a disk hit after reload. Each exact match reused 252 of 253 tokens. An edited Responses prompt reused 234. Cache tests distinguished discarded checkpoints from missing ones and restored a two-token RAM prefix after a four-token disk snapshot failed validation. | Verify cache loss reports under sustained memory pressure. |
| Reply reuse | Chat Completions, Messages and Responses reused 96 tokens from RAM and 160 from disk after a reload with a two-layer Qwen2. Responses also reused 96 tokens with `previous_response_id`. A stop string and a disconnect each left 64 reusable tokens with one and two slots. Simulated memory pressure discarded the first reply and retained its prompt. | Verify extended conversations and reply retention with rotating caches, quantized caches and standard speculative drafts. |
| Reasoning effort | Chat Completions, Messages and Responses accept effort independently of the thinking budget. SwiftLM compares rendered prompts to report distinct efforts. With the [Qwen4 compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja) and tiny synthetic weights, Chat and Messages both counted 70, 71 and 72 tokens at low, high and xhigh. | Verify generation quality at each effort on trained Qwen4 weights. |
| Reasoning replay | LMD encrypts stateless reasoning in Responses and hidden thinking signatures in Messages. After a broker restart, each API replayed the same 163-token prompt as before restart on Qwen3 0.6B. Messages token counting matched generation. The broker rejected altered ciphertext and cross-model replay. | Check longer tool histories and interoperability with additional clients. |
| Custom tools | [Qwen3 0.6B](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) called a custom echo tool in buffered and streaming Responses. The broker accepted the tool result by call ID. Messages returned a schema-constrained JSON answer. | Verify longer tool inputs and multiple custom calls in one turn. |
| MCP | The broker discovers tools, filters the catalog and executes explicit authenticated calls. Local stdio and Streamable HTTP servers verified discovery, access control and execution. | Verify interoperability with external servers. |
| Tokenization | The broker renders the generation template, counts chat tokens and encodes and decodes text. | Verify multimodal counts against each processor. |
| Scoring | SwiftLM scored text with synthetic Jina and Qwen3 rerankers. The broker answered a single-choice System One request and rejected an ordinary chat model for reranking. | Verify additional ranking heads, probability calibration and typed decision client compatibility. |
| PDF input | A sandboxed media process converts each inline PDF page into selectable text and a PNG. Apple Vision read both page labels in order through Chat Completions, Messages and Responses. The three-API test took 3.145 seconds in one debug run and 92.202 seconds in another. A sample of the OCR worker during the longer run showed TextRecognition calling ANECompiler. The broker also rejected 13 malformed PDFs, including nine concurrent requests in groups of three. Qwen3.5 0.8B identified red and blue pages with an open question but answered red for both when the question listed those choices. | Verify longer documents, sustained load and mixed text and graphics. |
| Media | The broker sampled four frames at 2 fps from each of two clips. Qwen3.5 0.8B identified both colors correctly. Apple Vision read a synthetic PNG. Apple Speech and two Core ML speaker models transcribed 27.8 seconds of synthesized speech and identified the returning speaker. | Investigate a Metal timeout during the first synthetic Qwen4 video request. The same request succeeded after two separate model reloads. Verify speaker accuracy on real recordings and overlapping speech. |
| Video cancellation | A buffered client and a streaming client disconnected while the debug host loaded Qwen3.5 0.8B. A third request shared the load. The host reported two cancellations and generated one reply. A subsequent stream returned the correct color and the completion marker. | Verify cancellation during sustained generation. |
| Usage | The broker saved hourly totals and restored them after a restart. Each metric tracks how many responses supplied that count. The status API reports cache reuse, active requests, host memory and stored responses. Retrieving a response and continuing from it counted two hits. Deleting it freed all retained bytes and the next lookup counted one miss. | Measure growth during sustained use and compare disk write and scheduler fields with [Splash status](https://github.com/incoai/splash/blob/1.8.0/docs/api.md#status-readiness-and-metrics). |
| Readiness and release | Release returned HTTP 409 while a 180-token request finished. Afterward, release stopped the worker processes and the broker stayed ready. Reload restored DFlash2, two slots and a three-token prefill size. A separate test verified alias and disk cache restoration. | Verify pressure and shutdown behavior on a live broker. |
| Scheduling | The router orders requests waiting for model slots by priority and promotes waiting requests every ten seconds. Two synthetic Qwen4 requests with 250 ms and 100 ms deadlines returned HTTP 504. The worker generated 20 of 180 and 15 of 200 tokens. Buffered and streaming disconnects also stopped the worker's generation. | Evaluate preemption of active generation and fairness under sustained contention. Compare per-token progress and phase reporting with the reference engines. |
| Model management | The CLI searches Hugging Face and downloads selected files. An isolated broker refreshed its catalog and served a tiny Qwen2 GGUF. A saved profile generated seven tokens with `ignore_eos`. An explicit `false` stopped the next request at the first end token without reloading. Claude Code, Codex and OpenCode each completed a local request with a synthetic model. | Verify multi-turn coding tasks and tool execution with a trained checkpoint. |
| Benchmarks | The CLI measures time to first text, generation and aggregate throughput, cache hits, DFlash2 acceptance and verification time. Two fixed-length runs produced 16 tokens each. Both controls stopped at the first end token and produced zero. In a separate broker test, 4-bit Qwen2.5 0.5B produced identical replies with and without a draft. Ordinary batching averaged 171 output tokens/s. A draft with the first two layers of the target averaged 108 tokens/s. | Compare trained drafts, longer contexts and cache hits. |
| Distributed inference | LMD partitions Llama weights and starts local or SSH workers. It checks each worker's checkpoint before sending the prompt. Three workers on one Mac matched all 12 single-worker token IDs on CPU and Metal for a 20-token prompt. Metal also matched after rebalancing the four layers from 1/2/1 to 2/1/1. A fourth worker reproduced the same output after restoring 5,120 bytes of attention state. | Verify discovery, SSH inference, cancellation, cache transfer and rebalancing across separate Macs. Compare [oMLX distributed inference](https://github.com/jundot/omlx/blob/v0.8.6rc1/docs/experimental/distributed-cluster.md), including Ring and JACCL. |
| SSH checkpoints | One and three SSH workers on loopback rejected a different model configuration. With matching files at different paths, three SSH workers matched all 12 local token IDs on CPU and Metal. A local worker and two SSH workers also matched after transferring 2,048 bytes of attention state for an eight-token prompt. | Verify separate machines with different home directories and independent copies of a checkpoint. |
| Quantized workers | Three workers ran [4-bit SmolLM 135M](https://huggingface.co/mlx-community/SmolLM-135M-4bit) on one Mac. Two used SSH over loopback. All 12 greedy tokens matched direct MLX inference after Metal rebalancing from 8/15/7 to 11/15/4 layers. CPU and Metal also matched after a local worker restored 460,800 bytes of attention state. Interrupting the coordinator stopped all workers. | Measure memory budgets and transport costs on separate Macs. |

The broker comparison used one Mac without competing builds. Each configuration ran one warmup and three timed pairs of concurrent requests. Each request used greedy decoding, 56 prompt tokens, zero cached tokens and 48 output tokens. Aggregate throughput divides 288 output tokens by total client time, including curl startup and HTTP. The three pairs took 1.68 seconds without the draft and 2.67 seconds with it. The draft used a truncated checkpoint for testing.
