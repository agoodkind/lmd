# LMD configuration

LMD reads `$XDG_CONFIG_HOME/lmd/config.toml` at startup. If `XDG_CONFIG_HOME` is unset,
LMD reads `~/.config/lmd/config.toml`. Omit settings to use their defaults.
Move custom broker values from the LaunchAgent environment into `[broker]` before upgrading.

```toml
[broker]
port = 5400
chat_max_concurrency = 4

[fan]
active_priority = 50
cooling_priority = 20
hold_seconds = 90
```

LMD checks for edits once per second. Prompt cache and idle timeout edits apply to
new requests and the next idle sweep, respectively. Other broker edits stop admission,
drain active HTTP and XPC requests, and restart the broker. If validation fails, LMD
logs the error and continues with its current settings.

`lmd bench` loads fan settings when a run starts. Benchmark workload files specify
prompts and model test cases.

## Broker settings

| Key | Type | Validity | Default | Meaning |
| --- | --- | --- | --- | --- |
| `host` | string | `localhost` or `[::1]` | `localhost` | Interface the HTTP broker binds. |
| `port` | int | 1..65535 | `5400` | TCP port for the OpenAI-compatible API. |
| `reserve_gb` | int | 0..8589934591 | `20` | The broker loads a model only if this much memory will remain free. |
| `swiftlm_binary` | path | non-empty, executable | `swiftlm/SwiftLM` beside `lmd-serve` | The SwiftLM model-runner binary the broker spawns. |
| `chat_max_concurrency` | int | >= 1 | `4` | Max concurrent chat requests per loaded model; excess requests queue for a slot rather than getting a 429. |
| `embedding_max_concurrency` | int | >= 1 | `1` | Max concurrent embedding requests per loaded model; excess requests queue for a slot rather than getting a 429. |
| `embed_batch_token_budget` | int or blank | positive, or blank for auto | `""` | Token budget for embedding batches; blank lets the broker choose from the resolved cache cap. |
| `embed_batch_max_rows` | int | >= 1 | `256` | Max input rows admitted into one embedding batch. |
| `embed_priority_max_inputs` | int | >= 0 | `2` | Max input count for requests that can use the embedding priority lane. |
| `embed_priority_max_tokens` | int | >= 0 | `2048` | Max token count for requests that can use the embedding priority lane. |
| `embed_slice_max_tokens` | int | >= 1 and <= embed_batch_token_budget when the batch budget is explicit. | `512` | The value limits tokens in each slice of a non-priority batch request. The host runs one forward pass per slice. A waiting priority request runs before the next slice. |
| `embed_priority_lane` | bool | true or false | `true` | Whether the embedding priority lane is enabled. |
| `battery_throttle_pct` | int | 0..100 | `20` | Battery charge at or below which the hard stop engages: new chat and embedding requests are refused with HTTP 503 while in-flight requests drain. Held until `battery_resume_pct`. `0` disables the monitor. |
| `battery_mild_pct` | int | 0..100, and `> battery_throttle_pct` and `< battery_resume_pct` | `35` | Battery charge at or below which the mild embedding slow-down engages. A plain band with no hold: it applies between this value and `battery_throttle_pct`, and turns off above it. |
| `battery_resume_pct` | int | 0..100 | `80` | Battery charge at or above which the hard stop releases. |
| `battery_highpower_override` | bool | `1/0`, `true/false`, `yes/no`, `on/off` | `true` | When on, being on AC power in the macOS High Power energy mode lifts the battery hard stop below `battery_throttle_pct`. The mild embedding slow-down still applies while charge is low, and Low Power Mode still forces the stop. |
| `disable_xpc` | bool | `1/0`, `true/false`, `yes/no`, `on/off` | `0` | Disable the XPC control surface used by `lmd` and `lmd-tui`. |
| `idle_minutes` | int | >= 0 | `15` | Idle minutes before a chat model is unloaded. |
| `embedding_idle_minutes` | int | >= 0 | `60` | Idle minutes before an embedding model is unloaded. |
| `data_dir` | path | non-empty | `/Users/you/Library/Application Support/io.goodkind.lmd` | Directory for sensor samples (`memory.jsonl`) and other broker data. |
| `sample_interval` | double | At least 0.1 seconds and less than 2⁶⁴ nanoseconds | `15` | Seconds between sensor samples. |
| `prompt_cache_max_tokens` | int or blank | positive, or blank for auto | `""` | Prompt-token ceiling for chat requests; blank lets the broker choose. |
| `prompt_cache_enabled` | bool | true or false | `true` | Whether the prompt cache is enabled. |
| `mlx_cache_limit_gb` | double or blank | At least one byte and less than 2⁶³ bytes, or blank | `""` | The broker uses available memory to set the embedding cache limit when this setting is blank. |
| `admission_max_waiters` | int | >= 1 | `256` | Maximum number of queued admission requests. |
| `admission_wait_millis` | int | >= 1 | `120000` | Time in milliseconds to wait for admission. |
| `eviction_settle_attempts` | int | >= 1 | `6` | Memory checks after eviction. |
| `eviction_settle_millis` | int | >= 0 | `250` | Milliseconds between memory checks after eviction. |
| `preemption_cooldown_millis` | int | >= 0 | `5000` | Milliseconds before a recently preempted model can reload under contention. |
| `idle_sweep_seconds` | int | >= 1 | `60` | Seconds between idle model sweeps. |
| `host_shutdown_seconds` | int | >= 1 | `5` | Seconds a model host gets to exit after SIGTERM. |
| `power_sample_seconds` | int | >= 1 | `15` | Seconds between battery checks. |
| `macmon_port` | int | 1..65535 | `8765` | Local port for reading temperature and load from macmon. |
| `macmon_binary` | path or blank | executable path, or blank to skip spawning macmon | `/opt/homebrew/bin/macmon` | Binary that samples system temperatures. |
| `prometheus_metrics` | bool | true or false | `false` | Enable the Prometheus metrics endpoint. |

## Fan settings

Use `fan_indices = []` to observe without setting fan speeds. Use `full_blast_rpm` for the high temperature target. Set `curve` to an array of inline tables with `temp_c` and `rpm`.

Under `[fan.activity]`, set `cpu`, `gpu`, `pressure`, or `inference_gpu` to arrays of inline tables with `percent` and `rpm`. CPU and GPU thresholds apply at or above the given load. Memory pressure thresholds apply at or below the given percentage of free memory.
| `usage_enabled` | bool | true or false | false | The broker saves hourly chat totals by model and serves them at `GET /swiftlmd/usage`. |

## Diagnostic switches

These are not part of the fail-fast config seam. They are read where they are
used and are normally unset (or `0`) in production.

| Key | Type | Meaning |
| --- | --- | --- |
| `LMD_TRACE_DISABLE_MLX_SNAPSHOT` | bool-ish | Set to `1` to skip live MLX memory snapshots, which avoids Metal initialization in environments (such as unit tests) where it would abort. Read at static initialization in `SwiftLMTrace`. |

## Provided by the system

| Key | Source | Meaning |
| --- | --- | --- |
| `XPC_SERVICE_NAME` | launchd | The Mach service identity; checked at startup, not operator configuration. |
