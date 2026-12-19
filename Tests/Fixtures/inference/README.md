# Inference reference inputs

The inference harness runs the repository's Swift, MLX and SwiftLM test exporters for generated cases. It copies the following independent inputs from the Phase 1 broker comparisons to each isolated run.

| Input | Origin and scope |
| --- | --- |
| Kimi K3 and K3.1 | The MLX LM K3 and oMLX K3.1 implementations produced the reduced weights and reference logits. Their seven-token vocabularies and BPE tokenizers define the comparison. |
| Qwen2 | The original dense and 17-token checkpoints supply fixed weights and token IDs for the integration and paired-draft requests. The harness checks projection shapes before changing the attention geometry. |
| Qwen3.5 | The cluster input includes the four-layer hybrid checkpoint and peer plans for one, two and three ranks. The video inputs include the fixed-answer checkpoint, red clip, two-minute clip and expected prompt counts. The harness resolves video URLs in its temporary copy. |
| DeepSeek V4.1, Inkling and Qwen3 Omni | The reduced reference exports retain the validated image, waveform, model and tokenizer combinations. The packed Inkling tokenizer declares its media markers independently of the model configuration. The Omni processor includes the video position metadata. |
| Speech | The overlapping synthetic voices and the independently recorded word and frame labels let the harness measure transcription and attribution separately. |

These inputs verify routing, cache consistency and reference output on small models. They do not measure trained-model accuracy.
