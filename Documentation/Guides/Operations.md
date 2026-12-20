# Operating a running lmd

This guide is for any tool or agent that calls a running lmd and needs to know what it is doing. It covers how to reach lmd, call a model, prove what lmd is doing, and recognize why a request was refused. For install and service lifecycle, see [AGENTS.md](../../AGENTS.md). For the metric and endpoint reference, see [Documentation/Reference/Metrics.md](../Reference/Metrics.md).

## Overview

lmd is a local inference and embedding server that speaks the OpenAI HTTP API on `http://localhost:5400`. It runs as the `io.goodkind.lmd.serve` LaunchAgent, and its source is at `~/Sites/lmd`.

lmd runs models on the GPU through Apple MLX and Metal. CPU usage is therefore not the signal for whether lmd is busy. A model can be at full load while the CPU sits near idle. To judge lmd, read its own state, described below, rather than CPU.

`config.toml` sets the interface and port. This guide uses the default `localhost:5400`.

## Reach lmd

Confirm lmd is up with a liveness check:

```
curl -s localhost:5400/health
# {"status":"ok","service":"swiftlmd"}
```

`/health` reports liveness only. It stays `200` whether or not a model is loaded, and whether or not inference is paused.

## Call a model

List the models lmd can serve, each with its kind:

```
curl -s localhost:5400/v1/models
```

Choose a model ID from the list. Use `GET /v1/models/{id}` to inspect its input capabilities. A saved profile uses the base model's weights. Explicit request fields override the profile defaults.

- Send chat requests to `POST /v1/chat/completions`, `POST /v1/responses` or `POST /v1/messages`. Send embeddings to `POST /v1/embeddings`. Send a text prompt in `prompt` to `POST /v1/completions`.
- For Responses custom tools, use `{"type":"custom"}` and set `format.type` to `text` or `grammar`. The grammar guides the model through the prompt. LMD does not enforce it. Return a `custom_tool_call_output` with the original `call_id`.
- For constrained JSON, send `response_format` with `json_schema` or `json_object` to Chat Completions. For Responses, use `text.format`. For Messages, supply a JSON schema in `output_config.format` or `output_format`. Alternatively, set one field in `structured_outputs` to `json`, `choice`, `regex` or `grammar`. For example, `{"structured_outputs":{"choice":["yes","no"]}}` limits the answer to those strings. Use `guided_grammar` for a standalone EBNF grammar.
- To require a function call, include its definition in `tools`. Set `tool_choice` to `required` or specify a function by name. Messages accepts `{"type":"any"}` or `{"type":"tool","name":"read"}`. The model proposes a call. The client controls execution.
- For bounded integer arguments in required calls, set both `minimum` and `maximum`. SwiftLM compiles the range into exact choices. Keep the total across selected tools at or below 1,024 choices. For example, a range of 1 through 100 uses 100 choices.
- Use standard decoding with uncompressed caches for constrained output or required function calls. Omit thinking, stop sequences, log probabilities and penalties. Set a positive temperature for sampling. A token limit can interrupt generation. Check the finish reason before parsing the result.
- Count prompt tokens with `POST /v1/chat/completions/count_tokens` or `POST /v1/messages/count_tokens`. Use the same messages and tools as the generation request.
- Set `store` to `false` in a Responses request to skip in-memory retention. The broker forgets stored responses on restart.
- Send a query and a text array in `documents` to `POST /v1/rerank` with a supported Jina, Qwen3, ModernBERT or XLM-RoBERTa reranker. Omit `instruction` for ModernBERT and XLM-RoBERTa sequence classifiers.
- Send up to 64 questions to `POST /v1/decisions`. Give each question a unique `name`, a `type` of `predicate`, `choice` or `score`, and `instructions`. Provide 2 to 255 choices or 2 to 10 ordered levels where applicable. LMD reports answers in request order. A chat model returns `refusal` when the final answer letters account for less than half of the next-token probability.
- Supply a string in `input` or a list of user messages. For images, include `input_text` and `input_image` parts in the message’s `content`. Set `image_url` to a base64 image data URL. OpenJev accepts one image. A compatible Qwen3.5 chat model uses the original order of the parts.
- Use a matching joint head for Clef, a D3 v1 readout for Decision 3.0, or a D1 checkpoint with an LFM2-VL or LFM3-VL backbone. Omit generation options and adapters for dedicated decision models. For Decision 3.0 videos, send inline video data URLs in `videos` to `POST /v1/systemone`. Image patches and video frames count toward the prompt limit.
- Set `defer_loading` on a Messages tool to omit its definition until a tool result includes a `tool_reference` with its `tool_name`. Include the same history when counting tokens.
- Request `GET /v1/audio/voices` to list local voices. Send a voice ID in `voice`, the text in `input` and `"model":"apple-tts"` to `POST /v1/audio/speech`. The response contains mono WAV audio. Limit the input to 4,096 characters.
- Send multipart audio to `POST /v1/audio/transcriptions` with `model=apple-speech` and a `file` field. Apple Speech requires installed language assets. To receive text as Apple Speech commits each segment, add `stream=true`. Append each `transcript.text.delta` value and read the full text from `transcript.text.done`. For speaker labels, omit streaming and set `response_format=diarized_json`. Install the compiled FluidInference models `pyannote_segmentation.mlmodelc` and `wespeaker_v2.mlmodelc` in `~/Library/Application Support/io.goodkind.lmd/diarization/`. Labels distinguish speakers within one recording. For multiple speakers, `speaker_activity` lists the start and end of each voice interval in seconds. Intervals can overlap. Each recognized word appears once in `segments`. An `unknown` label means the timeline could not identify a single speaker for that segment.
- Use `apple-vision-ocr` to read text from images or PDF pages. For GLM-OCR or DOTS-OCR, send still images to Chat Completions. Omit user text for the default recognition prompt or supply a custom instruction.
- For DeepSeek-OCR v1, load a floating-point checkpoint in vision mode and send a single user message with one image up to 640 × 640 pixels. Omit text to request Markdown or include an instruction. Use ordinary decoding without tools, preemption or disk snapshots.
- For dense GLM-4V, use a floating-point checkpoint and its matching image processor. Send text or one user image per conversation. Later turns can refer to the original image. Omit video and audio.

## Transcribe live audio

Use a native WebSocket client on the same Mac as LMD. Apple Speech accepts one live session at a time. Install the speech assets for the requested language.

1. Connect to `ws://localhost:5400/v1/audio/transcriptions/realtime` on the broker port. Omit the `Origin` header.
2. Within ten seconds, send `{"type":"start","model":"apple-speech","language":"en-US"}` as text. Omit `language` to use the current locale.
3. Wait for `{"type":"ready"}`. Send binary messages with 16 kHz mono audio. Use signed little-endian 16-bit PCM, omit the WAV header and send at most 256 KiB of complete samples per message.
4. Append the `delta` string from each `transcript.delta` event, including spaces. Start a new session before the transcript exceeds 1 MiB of UTF-8 text.
5. Send `{"type":"stop"}` as text after the last sample. Continue reading until `transcript.done` supplies the full transcript in `text`. Closing the socket early cancels transcription.

If LMD sends an `error` event, read `detail` before opening another session.

## Control generation and track progress

Set `temperature` to zero for greedy decoding. For sampling, use a positive temperature up to 2. LMD applies `min_p`, `top_k` and `top_p` in that order. The repetition penalty includes the prompt. Presence and frequency penalties count generated tokens only.

Set `ignore_eos` to `true` to suppress the model's end tokens. Specify an output limit. Client stop strings still apply. Messages reports a matching string in `stop_sequence`. Omit `ignore_eos` for structured output and for tool choices other than `auto`.

Set `logprobs` to `true` on a Chat Completions request to receive the chosen tokens and their log probabilities. Set `top_logprobs` from 0 through 20 to include ranked alternatives for each token. Use the `bytes` arrays to reconstruct characters that span multiple tokens. The response omits scores for hidden tool calls and tokens that the stop string removes or cuts short.

Set both `stream` and `return_progress` to `true` to receive `prompt_progress` before the first output token. Check `processed` against `total`. The processed count includes `cache`, the number of tokens the model reused. The `time_ms` field measures elapsed prompt processing time. Messages sends progress in `ping` events. Responses uses `response.in_progress`.

Chat Completions and Completions also report `generation_progress.generated` when SwiftLM provides a cumulative count. Inspect `active_requests` in `GET /status` for request age, phase and token counts. A connection notice alone does not end the `prefill` phase. The first output or a positive generation count changes the phase to `streaming`.

Check `cache_mode` for the attention cache policy after the broker selects a chat host. A request’s `kv_bits` overrides the profile and model defaults. For `turboquant`, `turbo_kv_bits` reports the selected precision even before a prompt qualifies for compression. The broker omits the policy when it cannot determine it.

For Chat Completions and text completions, set `stream_options.include_usage` to `true` to receive final token counts. Messages reports new input in `input_tokens` and reused input in `cache_read_input_tokens`. Responses includes both in `input_tokens` and reports reuse in `input_tokens_details.cached_tokens`.

Check the reasoning count in `usage.completion_tokens_details.reasoning_tokens` for Chat Completions, `usage.output_tokens_details.reasoning_tokens` for Responses and `usage.output_tokens_details.thinking_tokens` for Messages. These counts exclude the opening and closing markers. When SwiftLM matches a stop string, it counts each token through the match, including tokens that form a single character. It omits the stop string from the reply.

Read `timings` in a buffered SwiftLM reply or in the stream event with `finish_reason`, even when the stream omits usage. For Messages, read `message_delta.timings`. For Responses, read `response.timings` in `response.completed` or `response.incomplete`.

Compare `prompt_n` with `cache_n` to see how many prompt tokens SwiftLM reused. SwiftLM measures `prompt_ms` from admission to the first decoded text and `predicted_ms` from that point to completion. The prompt rate excludes cached tokens. The generation rate excludes all tokens in the first text fragment and returns zero for a single fragment. Check `predicted_n` for the full output count. When SwiftLM reports draft counts, compare `draft_n_accepted` with `draft_n` for that request.

## Check why a prompt needed more work

Read `usage.prompt_tokens_details` for Chat Completions and text completions. Read `usage.input_tokens_details` for Responses and `usage` for Messages.

1. Compare `prefix_tokens` with the reused input count. On an exact match, the model can replay the final token to predict the next one.
2. Check `state_source` for `memory` or `disk`. A null value means the request did not reuse a saved state.
3. Read `reuse_end` with `reuse_end_tokens`. For `prefix_end`, the count gives the length of the matching prefix. For `nothing_matched`, the count is zero. For `kv_without_state`, the count gives the matching tokens the model had to process again after the last usable checkpoint. For `disk_read_failed`, the count gives the length of the prefix the failed read could have restored.

Check `lost_state` to distinguish a discarded checkpoint or failed restore from a prefix that never had a saved checkpoint.

To reuse a generated answer, include the assistant turn in the next request exactly as the model produced it. For Responses, a stored `previous_response_id` supplies that history. SwiftLM compares token IDs after applying the chat template. An edit, a different image or a template that omits earlier reasoning can shorten the match.

For example, a 20-token prompt and 81 generated tokens complete three 32-token pages. A follow-up that repeats those tokens can resume at token 96. SwiftLM keeps the first reply checkpoint in RAM. After the client replays a matching page, subsequent replies that complete at least one full page beyond the prompt can also use the disk cache. Memory pressure can discard an unconfirmed reply while preserving its prompt.

## Set reasoning effort

Run `lmd load "$MODEL" --default-reasoning-effort low` to set a default for requests that omit both effort and the thinking switch. To force an effort for the entire load, use `--reasoning-effort` instead. Unload the model before changing either option. A request overrides a profile default. A forced load setting overrides both.

Inspect `reasoning` on `GET /v1/models/{id}` after loading. The `efforts` array lists grades that produce distinct prompts. A model that only switches thinking on and off can report an empty array. Check `aliases` for the grade the template accepts. For example, the Qwen4 template uses `high` for `medium`.

The request field depends on the API.

| API | Effort | Token limit for thinking |
| --- | --- | --- |
| Chat Completions | Set `reasoning_effort`. | Set `thinking_token_budget`. |
| Responses | Set `reasoning.effort`. | Set `thinking_token_budget`. |
| Messages | Set `thinking.type` to `adaptive` and choose `output_config.effort`. | Use `thinking.type=enabled` with `thinking.budget_tokens` of at least 1024. |

Use `none` or `off` to disable thinking, or `on` for the template's enabled default. The available grade names are `minimal`, `low`, `medium`, `high`, `xhigh` and `max`. A token limit requires a reasoning model and standard decoding. Leave room for the answer in the total output limit.

## Replay encrypted reasoning

- For Responses, set `store` to `false` or include `"reasoning.encrypted_content"` in the `include` array. Append the returned output items to the next input in order, including the reasoning item and its assistant message or tool call. LMD omits the reasoning text from these replies.
- For Messages, set `thinking.display` to `omitted` or `updates`. Keep the thinking block with its signature in the next assistant turn. For streams, collect the signature from `signature_delta` events.
- Use the same model ID for replay. Set `preserve_thinking` to `true` to keep earlier reasoning in templates that support it. Messages also accepts a `clear_thinking_20251015` edit with `keep` set to `all` in `context_management.edits`.

On first use, LMD creates `reasoning.key` in the current account’s LMD Application Support directory. Only the owner can read or write the key. Keep this key private. Deleting it prevents replay of existing encrypted items. The broker can reopen encrypted items after a restart. A restart clears its in-memory response IDs.

## Control request priority and duration

Set `priority` to `foreground`, `normal` or `background` on a Chat Completions, Completions, Messages or Responses request. The broker defaults to `normal`. When requests compete for a model slot, the broker selects the highest priority first. After ten seconds without progress, a waiting request gets foreground priority. The broker breaks ties by arrival time.

Run `lmd load "$MODEL" --parallel 1 --preemption` to let a higher-priority request interrupt generation. SwiftLM can pause ordinary text generation between prompt chunks or output tokens. Qwen3.5 DFlash can pause between prompt chunks or verification rounds. Batched speculative requests can also pause between verification rounds. Constrained decoding can pause between grammar decisions. SwiftLM retains the cache and sampling state for up to two suspended requests. The original deadline still applies. Progress resets the ten-second wait.

The broker reserves additional cache memory for suspended requests. Set `--context-length` if the checkpoint omits its context window. Omit preemption for Core ML prefill, TurboQuant and multi-token prediction (MTP).

Set `timeout` to a positive number of seconds to limit the request. The deadline includes the wait for a slot and inference. Before streaming starts, an expired request returns HTTP 504. After headers, the deadline ends the stream. Check `requests.timed_out` on `GET /status` to distinguish timeouts from cancellations.

## Send a PDF

Choose a vision model or `apple-vision-ocr`. Send the PDF in a user message with the content part for the selected API.

| API | Content part | PDF data |
| --- | --- | --- |
| Chat Completions | `file` | Set `file.file_data` to a base64 PDF or a `data:application/pdf;base64,` URL. |
| Responses | `input_file` | Set `file_data` to a base64 PDF or a PDF data URL. |
| Messages | `document` | Set `source.type` to `base64`, `source.media_type` to `application/pdf` and `source.data` to the base64 PDF. |

Remove encryption before sending the PDF. LMD reads the text and renders an image for each page in order. Limit each request to 64 images including PDF pages. PDF source data, extracted text and rendered PNGs share a 64 MiB limit. The renderer stops after 30 seconds.

## Connect MCP tools

1. Store the bearer token in a private file. Create `mcp.json` in the broker's `LMD_DATA_DIR`. Set `apiKeyFile` to the absolute path of the token file.
2. Set `mcpServers` to an object with one entry per server. For a local process, specify an absolute `command` and optional `args` and `environment` arrays. List environment variable names only. For a Streamable HTTP server, specify its `url` instead. Set each server's `tools` array to restrict the available tools.
3. Set `exposeTools` to `true` to include tool definitions in authenticated chat requests or `false` to use only the MCP endpoints. Restart the broker.
4. Send the token in the `Authorization: Bearer` header. Check `GET /v1/mcp/servers` and `GET /v1/mcp/tools` for the available tools.
5. Review any tool call the model proposes. To execute it, send `tool_name` and an `arguments` object to `POST /v1/mcp/execute`. Use the exact `server__tool` identifier from the tool list.
6. To continue a Chat Completions conversation, append the assistant message containing the call. Add a `tool` message with the result in `content` and the call’s `id` in `tool_call_id`. Send the updated messages with `tool_choice` set to `auto`.

## Load a GGUF model with vision

1. Select language weights and a matching Qwen vision projector in the same directory. The projector converts images and video frames into inputs for the language model. Use a dense Qwen3-VL checkpoint for DeepStack. Qwen3.5 and Qwen4 require projectors without DeepStack.
2. Run `lmd pull unsloth/Qwen3.5-0.8B-GGUF --format gguf --file Qwen3.5-0.8B-Q4_K_M.gguf --projector mmproj-F16.gguf` to download a small example. LMD validates the pair before publishing it. For split models, LMD downloads every shard and reports the first shard as the model ID.
3. Set `MODEL` to the reported path. Run `lmd load "$MODEL" --estimate-only --echo-load-config` to include the projector in the estimate. Remove `--estimate-only` to load the model.
4. To use only text, unload the model and run `lmd load "$MODEL" --language-only`. LMD skips the vision encoder and rejects image input on that load.

For local files, place the projector beside the first shard. Prefix the full model filename with `mmproj-` to select a specific pair. LMD also recognizes a single unassigned `mmproj*.gguf` in that directory. An explicit pairing from `lmd pull` takes priority.

## Quantize a local text model

Choose a floating-point MLX text checkpoint with its tokenizer. Conversion requires memory for the full model. LMD rejects checkpoints with auxiliary vision, audio or prediction weights.

1. Set `MODEL` to the local model ID or directory. Set `OUTPUT` to a new directory outside the source model, under an existing parent directory.
2. Run `lmd quantize "$MODEL" "$OUTPUT" --mode affine --bits 4 --group-size 64`. The command reloads the converted checkpoint and checks for finite scores before it saves the output directory.
3. Compare answers with the original model using the same prompts and sampling settings.

For a fixed format, use `--mode mxfp4`, `--mode mxfp8` or `--mode nvfp4` and omit the bit count and group size.

## Estimate and load a chat model

1. Run `lmd ls` to identify the local model. Set `MODEL` to its ID.
2. Run `lmd load "$MODEL" --context-length 4096 --parallel 2 --estimate-only --echo-load-config` to inspect memory requirements. A lower bound excludes allocations the broker cannot predict.
3. Run the same command without `--estimate-only` to load the model. Inspect the active settings in the TUI library.
4. Run `lmd unload "$MODEL"` to release the model.

For dense Qwen3.5, run `lmd load "$MODEL" --dflash`. LMD selects a local full-attention draft when exactly one matches the target and context. If several match, add `--draft-model "$DRAFT"` to choose one. Omit prompt cache options.

For Qwen4 MoE text or Qwen3.8 27B, add `--dflash2` to select a compatible local Inco draft. Use `--draft-model` to select a specific checkpoint. Run `lmd search Qwen4 --draft` to find Qwen4 draft repositories.

For images with a dense Qwen3.5 or Qwen3.8 draft target, use a vision checkpoint or a Qwen3.5 GGUF with a matching projector. Load one slot with `--echo-load-config` and check that `chat.dflash_target` reports `vision`. Use the default MLX cache formats and omit preemption, expert streaming, disk snapshots and additional prompt cache entries. Add `--language-only` for text input alone.

To apply a low-rank adaptation (LoRA) to the language model, run `lmd load "$MODEL" --adapter "$DIRECTORY" --echo-load-config`. Choose an MLX or PEFT adapter for the decoder’s linear projections. Use ordinary MLX generation without speculative decoding, expert streaming or a separate prefill backend.

Check `chat.adapter_digest` for the revision. The broker includes the configuration and weight contents in the digest. Unload the model before changing adapters. Saved prompts require a matching revision.

To read selected experts from SSD, run `lmd load "$MODEL" --stream-experts --language-only --echo-load-config`. Choose a Qwen4 or Qwen3.5 MoE GGUF checkpoint, or Qwen4 MoE or converted MiMo V2 safetensors that stack the gate, up and down projections by expert. For split GGUF checkpoints, use the first shard as the model ID.

Use one generation slot and omit speculation, preemption, Core ML and TurboQuant. Check `memory_estimate.expert_streaming` for the file bytes, expert cache and temporary memory budget. SwiftLM keeps the shared weights in memory. If a shard changes during inference, reload the model before retrying.

For a Qwen3.5 checkpoint with an embedded prediction head, run `lmd load "$MODEL" --mtp --echo-load-config`. SwiftLM proposes one token per round. GGUF models require one embedded prediction layer.

For image input, choose a Qwen3.5 vision checkpoint in safetensors format or a dense or mixture-of-experts Qwen3.5 GGUF with a matching projector. Check that `chat.mtp_target` reports `vision`. Add `--language-only` to load the text model without the vision encoder.

For a separate Qwen prediction head, use a compatible safetensors target and run `lmd load "$MODEL" --mtp --draft-model "$ASSISTANT"`. Use the same command with a vision-language target for Gemma 4 and Gemma 4 Unified. Omit the disk cache option for MTP.

Run `lmd load "$MODEL" --spec-prefill --draft-model "$SCORER"` for Qwen2, Qwen3, Qwen3.5, Qwen3.8 or Llama text models. Choose two local MLX checkpoints with identical tokenizers and vocabulary sizes. Each needs at least one full-attention layer. For Qwen3, only the scorer can use a mix of full and sliding attention. Add `--language-only` if the target also supports vision. Omit speculative decoding, preemption, Core ML and TurboQuant.

SpecPrefill scores the uncached conversation after the initial system and developer instructions. It requires more than 8,192 tokens to score and room for eight additional positions in the scoring model. Shorter prompts and inputs beyond the scorer’s capacity use ordinary prompt processing. Check `timings.specprefill_skipped_n` for the number of tokens the target omitted. Sparse processing can change the answer. LMD does not save sparse attention state for later requests.

Use `--kv-bits 4` or `--kv-bits 8` for affine attention caches during ordinary text generation. Omit the context cap, speculation, preemption, expert streaming, TurboQuant and Core ML prefill. For a vision checkpoint, also select `--language-only`. A `kv_bits` value in a request overrides the profile and load defaults. LMD estimates memory for the eight-bit override even when the model defaults to four bits.

For ordinary text generation, use `--turbo-kv` for three bits or select 2, 2.5, 3, 3.5, 4, 6 or 8 with `--turbo-kv-bits`. SwiftLM compresses eligible cache layers after 8,192 tokens. Fractional widths use the lower bit count for keys and the higher count for values. Boundary layers use eight-bit affine quantization. Omit the context cap, speculation and Core ML prefill. For a model with a vision projector, also select `--language-only`. Omit TurboQuant for Qwen4 models that require uncompressed indexer history.

For Qwen4 MoE text, run `lmd load "$MODEL" --dflash2 --parallel 2` to let two requests share draft generation and target verification. Set `--prefill-size` to control how many prompt tokens each request processes per step. The `usage.dflash` object in each chat response reports how many draft tokens the target accepted and how long verification took.

For Qwen3.5 vision models in safetensors format, set `--context-length` to reserve image space across the full context. For ordinary decoding without a context limit, LMD uses the processor’s default budget for one image and marks the estimate as a lower bound. LMD counts shared weights once and estimates the combined image grid for each slot. `allocator_padding_bytes` reports how much the Metal weight allocations exceed the catalog size.

GGUF estimates include decoded weights, Metal buffer padding, per-slot attention caches and temporary workspace. A lower bound can exclude temporary allocations during loading or inference. The broker keeps the last measured peak for each chat model until it restarts. With matching weight sizes, context length and chat options, `reservation_bytes` uses the larger of the estimate and that peak. `--memory-limit-mb` sets the MLX reclamation threshold during loading and inference. Memory use can exceed that value.

Check `layer_cast_bytes` and `output_cast_bytes` for temporary buffers when the model converts projections to FP32. The estimate already includes these per-slot costs when it knows the token count. Do not add them to `total_bytes` again.

To process the first 64 tokens of a cold prompt with Core ML on macOS 15 or later, use a local dense Qwen2, Qwen3 or Llama checkpoint with full attention and unscaled rotary positions.

1. Run `lmd export-prefill "$MODEL" --tokens 64` to compile the model. The exporter writes `prefill.mlmodelc` in the model directory. It accepts floating-point and MLX affine weights and stores them in half precision. Move an existing bundle before exporting again.
2. Run `lmd load "$MODEL" --coreml-prefill` with one text slot. Omit the context cap and draft model.
3. Send a chat prompt longer than 64 tokens. Core ML chooses between the CPU and the Neural Engine. MLX processes the remaining tokens and generates the reply. MLX handles shorter prompts and prompts of exactly 64 tokens on its own.

Use `--active-kv-disk-mb` to limit temporary attention storage during a single text request. Select Qwen2, Qwen3 with full attention or Llama. For example, run `lmd load "$MODEL" --active-kv-disk-mb 512 --context-length 8192 --parallel 1`. Use ordinary MLX decoding without speculation, compression, preemption or saved prompts.

SwiftLM reads older keys and values from a temporary file during attention and closes the file when the request ends. Check `active_kv_read_bytes` and `active_kv_write_bytes` in `timings` for the number of bytes SwiftLM transferred. If a request exceeds the quota, SwiftLM reports `kv_disk_quota`. Increase the quota or shorten the context.

For ordinary decoding or DFlash2, use `--prompt-cache-entries` to limit prefixes in RAM and `--prompt-cache-disk-mb` to allocate disk space per model. Disk snapshots contain token IDs and model state. Use `lmd cache list` to inspect their sizes. After confirmation, `lmd cache clear "$MODEL"` deletes disk snapshots for that model. Unloading the model releases its in-memory cache.

For affine disk reuse, choose a text model that initializes every layer with affine storage.

For Qwen2, Qwen3, Qwen3.5 or Qwen4 MoE text models with full attention, use `--kv-format bf16` or `--kv-format int8`. INT8 uses a separate scale for each key and value vector. Qwen4 MoE also supports `--kv-format nvfp4` and keeps the sparse index at its original precision.

Use ordinary decoding or Qwen4 DFlash2 with these formats. Select `--language-only` for a vision checkpoint. Omit other attention compression, preemption, Core ML and SpecPrefill. The context limit applies to the combined prompt and reply.

For Qwen3.5 and Qwen4 MoE models with recurrent layers, use `--state-format bf16` to store active recurrent state at half the default FP32 size. The model still computes each state update in FP32. Use MLX prefill and omit separate drafts except for DFlash2.

To compress recurrent state on disk, set a positive disk quota and add `--recurrent-snapshot int8`. Use native attention or `--kv-format`. For a vision checkpoint with ordinary decoding, select `--language-only`. Use `--recurrent-snapshot exact` or omit the option to save the active precision.

For DFlash2, set `--context-length` when estimating memory. The `prompt_snapshot_bytes` estimate covers the saved target state and the layer outputs the draft uses. The `history_snapshot_bytes` estimate adds space for earlier recurrent checkpoints and the latest complete reply page. Both estimates scale with `--prompt-cache-entries`. Active generation caches scale with `--parallel`. LMD omits both snapshot estimates when it lacks a token count.

To isolate prompt reuse, supply a nonempty `cache_salt` string in each chat or text completion request. Use the same value only for requests that can share prefixes. Run `lmd cache live "$MODEL"` to inspect hit counts and storage while the model runs. The `--clear` option deletes both RAM and disk entries for the model and its profiles after confirmation. The `retained_tensor_bytes` field counts the logical size of saved tensors, including recurrent checkpoints. It counts each shared block once and excludes allocator overhead.

Compare `retained_reply_bytes` and `retained_checkpoint_bytes` to see how much memory the last reply and earlier recurrent states use. For DFlash2, `retained_feature_bytes` includes the draft inputs from both prompts and replies. These measurements overlap. Changing the target layers the draft uses prevents reuse.

## Release idle model memory

Send `POST /v1/memory/release` with an empty body or `{}` to stop all idle model hosts, including pinned ones. The broker checks all models before it stops any. HTTP 409 means a request, load or another release prevented the operation. HTTP 503 means the broker could not finish the operation in time or has started shutting down.

The next request for each model restores its load settings, including its identifier and draft. Disk snapshots remain available. Run `lmd unload "$MODEL"` to discard the saved settings instead.

## Run a benchmark

Set `parallelism_per_model` in the benchmark configuration to the number of simultaneous requests. Run `lmd bench run "$CONFIG"` against the default local broker or supply `--port` for an isolated broker. The aggregate rate divides successful output tokens by elapsed time from the first request to the last reply. Model loading finishes before that interval starts.

For repeated trials, set `warmup_batches` to 1 and `measured_batches` to 5 in the JSON or TOML configuration. Each batch runs `parallelism_per_model` copies of the same prompt and variant. The trial summary excludes warmups and reports median and 95th percentile request latency. Set `sustained_seconds` to 1800 for at least 30 minutes of active batches. LMD saves each trial in a separate directory under the results directory.

Add `--measure-device` to sample host memory, power, temperature, thermal state and disk activity during repeated trials. This option requires a running macmon server at [the local metrics endpoint](http://127.0.0.1:8765/json). The readings include other processes on the Mac.

To benchmark an existing local oMLX or Splash server, select the same model ID in the configuration and start the server with that model. Run `lmd bench run "$CONFIG" --engine omlx --port "$PORT"` or select `--engine splash`. LMD checks the model catalog and leaves the server’s loaded models alone. Each engine uses a separate results directory. Compare runs only when the checkpoint, quantization, prompt, context limit and sampling settings match.

Set `cold_prompt_cache` to `true` in a variant to measure requests without prompt reuse. LMD assigns each broker request a unique cache salt. For oMLX, LMD disables new cache entries with `X-oMLX-Cache-Store: off`. Start oMLX with an empty cache because it still checks existing entries. Disable prompt reuse on the Splash server. The benchmark rejects a response if the server omits the cached token count or reports a cache hit. This setting does not unload weights or clear the operating system’s file cache.

To compare runs at a fixed output length, set `ignore_eos` to `true` and specify `max_tokens` in a JSON or TOML variant. Use a separate variant with `ignore_eos` set to `false` for a control. Compare `benchmark.requested_ignore_eos` with the actual `benchmark.completion_tokens` in each result.

To compare ordinary greedy decoding with oMLX, set `temperature` to zero and `normalize_greedy` to `true` in the LMD variant. SwiftLM computes log probabilities in the model's original precision before choosing the highest score. Rounding can change which token wins a tie. Omit the setting to compare raw scores. The benchmark sends this option only to LMD.

Set `temperature`, `top_p`, `top_k` and `seed` in each variant to compare sampling settings across engines. Compare accepted and proposed tokens alongside request latency. SwiftLM reports phase times in milliseconds.

- For serial DFlash, `draft_ms` measures the time the host spends submitting drafts, including proposals for the next cycle. The GPU can still be computing those proposals when verification or replay begins. Both `verify_ms` and `replay_ms` can include that wait.
- For batched DFlash2, each request reports the full batch draft and verification times. `verify_ms` also includes the request's token selection. After a rejection, `replay_ms` includes the wait for the restored cache. Do not sum shared times across requests.

Inspect `benchmark.output_gap_seconds` for the median, 95th percentile and maximum delay between nonempty text or reasoning events. A single event can include several tokens. LMD omits these measurements when the stream contains fewer than two output events.

## Run Llama, Qwen2, Qwen3 or Qwen3.5 workers

Run `lmd cluster infer peers.json --model "$MODEL" --ring --max-tokens 12 1 42` with at least two local workers. Replace `1 42` with the prompt token IDs. Each worker sends its output tensor to the next worker over loopback TCP. The final worker returns the prediction to the coordinator. Omit `--ssh` with `--ring`.

Run `lmd cluster ring` to check MLX communication on this Mac. Three local processes verify each sum and report the time in nanoseconds. This command does not load a model or measure network performance between Macs.

1. Install the same LMD version on each Mac. Copy identical safetensors shards and configuration files to each Mac, including the coordinator. Choose a bias-free Llama, dense Qwen3 or dense Qwen3.5 checkpoint, or a Qwen2 checkpoint with query, key and value biases. Use SiLU and default rotary embeddings. Qwen3 requires full attention, explicit head dimensions and query and key normalization weights. Qwen3.5 workers use the text layers and accept both full attention and gated delta layers. LMD supports floating-point weights and MLX affine quantization. Keep the scales and biases for each packed matrix, including any in separate shards.
2. Set `MODEL` to the checkpoint directory on the coordinator. Reserve memory for the operating system, activations and attention cache. Set `LOCAL_BYTES` and `REMOTE_BYTES` to the remaining weight budgets.
3. Run `lmd cluster inventory --model "$MODEL" --peer "local=$LOCAL_BYTES" --peer "studio=$REMOTE_BYTES" > peers.json`. Replace `studio` with a configured SSH host. Check the layer assignments with `lmd cluster plan peers.json`. If the model shares its input and output weights, each endpoint needs a copy when the first and last layers run on different workers.
4. Run `lmd cluster infer peers.json --model "$MODEL" --max-tokens 16 --ssh studio 1 42 > result.json`. Replace `1 42` with prompt token IDs. If `studio` stores the checkpoint in a different directory, add `--peer-model studio=/Volumes/Models/TinyLlama`. Each peer runs locally unless an explicit `--ssh` option selects it. Remote workers require an established SSH host key, noninteractive authentication and `lmd` on the remote SSH command path. Use `--ssh-executable` with an absolute path without spaces to select a specific binary on every SSH peer. Add `--ssh-config "$SSH_CONFIG"` to use a separate OpenSSH configuration file for all remote workers.
5. Add `--measure-transport` to measure round-trip latency and payload throughput between the coordinator and each worker. Under `timings`, check `transport.prompt` and `transport.decode` for the JSON encoding and decoding time at both ends. The remaining time includes transfer and scheduling.
6. Add `--rebalance-from result.json` to another run with the same peers in the same order and the same connection types. Supply a single inference result or the output from `--batch`. Save the new output to a different file.

Check `rebalance.planningMS` for the time the coordinator spent selecting a layer assignment. LMD weights each request by its decode step count. A request that stops during prompt processing does not contribute a decode sample. `previousPeakMS` and `selectedPeakMS` predict the slowest worker’s time per decode step under each assignment. Compare actual runs before drawing conclusions about latency.

With `--ring`, check `ringSetupMS` for connection time and `ringSentBytes` for total activation bytes. Inspect `ringPrompt` and `ringDecode` for each phase. Each worker reports the bytes it sent and received, including precision headers. `receiveWaitMS` includes time waiting for earlier workers to compute. LMD excludes that wait from the placement estimate. The coordinator probes its own control channel when `--measure-transport` is active.

To keep workers open across requests, run `lmd cluster infer peers.json --model "$MODEL" --max-tokens 16 --batch`. Enter one JSON array of prompts per line. For example, enter `[[1,42,7],[1,42,9]]` and then `[[1,42,9,12]]`. Each response line lists results in input order. End standard input to close the workers.

Each worker retains up to two prompts and selects the longest reusable prefix. Check `cachedTokens` for the number of prompt tokens each request reused. Exact matches process the final token again. Local and SSH workers can process different prompts on separate ranks at the same time. TCP Ring alternates between two requests after each complete exchange. Omit `--local-decode` in batch mode.

To check the broker’s reservation before loading, run `lmd load "$MODEL" --cluster peers.json --estimate-only --echo-load-config` with the same transport, context and generation options. The `cluster_overhead_bytes` field includes runtime and TCP Ring buffers for local workers. The broker excludes workers on SSH peers from its local memory budget.

For Qwen3.5 with recurrent layers, workers can resume just before or just after the final token of either retained prompt. Appending tokens reuses the entire matching prompt. Replacing the final token reuses the preceding tokens. An earlier edit requires a fresh start unless the other retained prompt supplies a compatible checkpoint.

To keep the workers available across CLI invocations, use the broker.

1. Run `lmd load "$MODEL" --cluster peers.json --max-tokens 16`. Use the same SSH or Ring options as for direct inference. The broker checks the inventory against the checkpoint and waits for all workers before reporting the model as loaded.
2. Run `lmd cluster generate "$MODEL" 1 42` or use `lmd cluster generate "$MODEL" --batch` with the same JSON lines as direct inference. Each result includes the generated token IDs, the reused prompt length and the worker timings.
3. Run `lmd unload "$MODEL"` to stop the coordinator and workers.

Use XPC for cluster settings and token batches. The broker rejects ordinary chat requests for a cluster model. A canceled batch discards the active worker sessions. The next request can restart the workers from the saved configuration.

If setup reports a checkpoint mismatch, compare the weight files, model configuration and optional generation configuration across the Macs. When all workers use SSH, the coordinator reads its local checkpoint once to check the workers' digests before sending the prompt.

To run only prompt processing on the selected peers, add `--local-decode` and request at least two tokens. The peers generate the first token, then a worker on this Mac restores each layer’s attention cache or its convolution history and FP32 recurrent state. Use a single floating-point precision for dense weights, scales and biases. The full text model must fit locally. Set `--local-decode-bytes` to cap the space for weights, caches and transfer buffers. Check `transferredCacheBytes`, `cacheTransferMS` and `localDecodeTiming`. If the first token ends generation, the workers skip cache transfer.

## Check what lmd is doing

Use `GET /ready` for admission checks. The endpoint returns HTTP 503 during release, a power pause, critical memory pressure or shutdown. A model can be ready to restore even when its weights are absent from memory.

Use `GET /status` to inspect current requests, model loads, queued work, memory, cache reuse and stored responses. Request counters cover chat, scoring, tokenization and embedding calls. The cache rates include only responses with both prompt and cached token counts. The memory peak uses observed totals and individual allocator peaks. The broker does not add peaks from different times.

The quickest view needs no curl:

```
lmd status
```

The CLI lists the state and size of each loaded model. After a model host reports its memory use, the CLI also shows its resident set size (RSS), MLX active memory, cached memory and peak allocation. For chat models, the load peak covers startup before the first request. The TUI library displays these MLX measurements beside the estimate.

For a script, read the same state over HTTP:

```
curl -s localhost:5400/swiftlmd/loaded
```

The broker reports `allocated_gb`, `available_gb`, `reserve_gb` and a list of loaded models. Each entry includes `in_flight_requests`. Inspect `memory.allocator.sampled_at` for the time of the latest measurement. The broker counts the larger of RSS and the sum of active and cached MLX bytes. These measurements can overlap on Apple silicon. Until the first sample, the broker uses the model's weight size.

For GPU memory and per-phase timing, read the metrics snapshot:

```
curl -s localhost:5400/swiftlmd/metrics
```

Its trace records carry `mlx_active` and `mlx_peak`, the live and high-water GPU memory MLX holds. Its broker gauges report the loaded-model count and available memory. For spans correlated by `request_id` across lmd and each model host, read `/swiftlmd/traces`.

> Note: These read-only routes stay available even while inference is paused, because battery gating never touches them. You can always prove lmd's state without unpausing or restarting it.

For an OS-level cross-check of GPU activity, use macmon, or `sudo powermetrics --samplers gpu_power`. Read lmd's own signals first, and treat the OS view as secondary confirmation.

The field-by-field reference for every metric, phase, and trace attribute lives in [Documentation/Reference/Metrics.md](../Reference/Metrics.md).

## Export to a collector

lmd can push its telemetry to external systems. Both are off by default:

- **OpenTelemetry**: set `OTEL_EXPORTER_OTLP_ENDPOINT` to export metrics and per-request spans to an OTLP collector. Each process identifies as `service.name` (`lmd-serve` or `lmd-model-host`) with `service.instance.id` set to its metrics source.
- **Prometheus**: enable `prometheus_metrics` in the broker configuration to serve Prometheus text at `GET /metrics`.

lmd writes temperature, battery, and power samples to `memory.jsonl` in the configured data directory. [Metrics reference](../Reference/Metrics.md)

## Handle a refusal or slowdown

Each state below has a cause and a recovery. Recognize the symptom, then apply the fix.

- **Battery pause.** lmd paused inference to preserve battery. New chat and embedding requests return HTTP `503` with `{"error":{"type":"service_paused","message":"service paused to preserve battery (battery)"}}`, and active requests drain. lmd resumes when the charge meets `battery_resume_pct`. With `battery_highpower_override` enabled, lmd also resumes on AC power in macOS High Power Mode.
- **Slower embeddings on battery.** In a mild battery band, lmd paces embedding requests and leaves chat untouched. Connect power to lift the pacing.
- **Wrong model kind.** A chat request against an embedding id, or the reverse, returns HTTP `400`. Call `/v1/models` and pick an id whose `kind` matches the request.
- **Model unloaded after idle.** lmd uses `idle_minutes` for chat models and `embedding_idle_minutes` for embedding models. The first request after an idle unload waits for the model to load.
- Free memory or unload another model if loading would take free memory below the configured `reserve_gb`.

The thresholds and every configuration key live in [Documentation/Reference/Configuration.md](../Reference/Configuration.md).

## Read the logs

For a narrative of what lmd did, tail the unified log:

```
log stream --subsystem io.goodkind.lmd --info
```

Each source logs under a PascalCase category such as `Broker`, `ModelRouter`, or `BackendTrace`, so you can filter the stream by category. The logs are the narrative plane, and the metrics endpoints above are the state plane. [README.md](../../README.md) has more log recipes.

## See Also

- [Documentation/Reference/Metrics.md](../Reference/Metrics.md): the metric, endpoint, and trace reference.
- [Documentation/Reference/Configuration.md](../Reference/Configuration.md): every `lmd-serve` configuration key.
- [README.md](../../README.md): install, the OpenAI surface, and log recipes.
