# LMD features

LMD serves two workloads over local HTTP.

| Request | Behavior |
| --- | --- |
| `POST /v1/embeddings` | NV-Embed accepts individual strings and batches. It excludes padding from mean pooling and normalizes each vector. It supports unquantized, affine and MXFP8 weights. |
| `POST /v1/chat/completions` | Video requests accept local files, a sampling rate and a frame limit. Gemma 4 preserves frame timestamps and processes up to four matching frames per pass. The broker supports streaming and buffered replies. It rejects requests without video with HTTP 400. |

The broker discovers compatible checkpoints in LM Studio directories, the Hugging Face cache and additional model roots. It starts one host per model and manages idle eviction, admission under memory pressure, cancellation and battery throttling.

| Operation | HTTP interface |
| --- | --- |
| Check availability and discover models | `GET /health`, `GET /v1/models`, `GET /swiftlmd/loaded` |
| Load a model | `POST /api/v1/models/load`, `POST /swiftlmd/preload` |
| Unload a model | `POST /api/v1/models/unload`, `POST /swiftlmd/unload` |
| Inspect metrics, traces and events | `GET /swiftlmd/metrics`, `GET /swiftlmd/traces`, `GET /swiftlmd/events` |
| Scrape Prometheus metrics when enabled | `GET /metrics` |

LMD supports OpenTelemetry export. The CLI provides `serve`, `ls`, `status`, `load`, `unload`, `embed`, `pull` and `rm`.
