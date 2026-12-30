# Run local inference with LMD

Use a running LaunchAgent with at least one supported model. The examples use the default local HTTP port.

## Check the broker

1. Run `curl -fsS http://localhost:5400/health`.
2. Run `curl -fsS http://localhost:5400/v1/models` and select an identifier with the appropriate model kind.

## Embed text

Run `lmd embed -m nvidia/NV-EmbedCode-7b-v1 -t "Find the frame sampler"` with the installed model identifier.

## Analyze a local clip

1. Replace the model identifier and local file URL in this request. The broker must be able to read the file.
2. Run the request. The sampler selects up to 16 frames per second and stops at the source frame rate. The frame limit applies to the entire clip.

```sh
curl -fsS http://localhost:5400/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local-gemma-4",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Describe the motion."},
    {"type": "video_url", "video_url": {"url": "file:///tmp/clip.mov", "fps": 16, "max_frames": 208}}
  ]}]
}'
```

Set `stream` to `true` for incremental output. The broker rejects requests without a video.


## Inspect the running models

1. Run `lmd status` to inspect memory use and loaded models.
2. Check the [metrics and traces](../Reference/Metrics.md) for request activity.
3. Run `log stream --subsystem io.goodkind.lmd --info` to inspect model loading and eviction.
