# Adding models — current status and plan

**Decoder path: header-driven.** The decoder reads its dimensions from the blob header (format v2, written by `host/qwen/pack_model.py`):
layers, hidden size, FFN size, attention heads, KV heads, head dim, vocab, RoPE theta, RMSNorm epsilon. Any **Qwen2-family** checkpoint
(q/k/v biases, SwiGLU, RoPE with rotate_half, tied embeddings) that fits the limits below works by packing it; tested with Qwen2.5-0.5B and Qwen2.5-1.5B.
Limits checked by the engine at load time (it prints `unsupported model ... error N` otherwise): hidden ≤ 2048 and a multiple of 128,
heads × head dim = hidden, head dim 64 or 128, q+k+v width ≤ 3072, FFN ≤ 12288, vocab a multiple of 128, ≤ 64 layers, blob ≤ 1.5 GB.
The context length is 1024 tokens (lowered automatically if the KV cache would not fit its 96 MB).

**Encoder path: still fixed** to Bilge-embedding-1B (d=2048, 16 layers, 32/8 heads, FFN 8192, bidirectional, llama3-scaled RoPE).

| Model | INT8 blob | Carveout needed |
|---|---|---|
| Qwen2.5-0.5B | 475 MB | stock 512 MB |
| Bilge-embedding-1B | 940 MB | 1024 MB (`c7x-llm window 1024` on the board, or `task board:overlay SIZE=1024`) |
| Qwen2.5-1.5B | 1477 MB | 1536 MB (`task board:overlay SIZE=1536` or `c7x-llm window 1536`), the maximum: DDR ends at `0x900000000` |
| Qwen2.5-3B and larger | > 3 GB | does not fit (would need INT4 weights) |

## What a new model family needs
1. **Header fields** for what differs from Qwen2: untied lm_head, no q/k/v bias, other RoPE variants (llama3 scaling), other norms/activations.
2. **A packer** (`host/<family>/pack_*.py`): read the HF checkpoint, map tensor names, SmoothQuant + INT8, calibrate output shifts, write tiles.
3. **Constraints to check at pack time:** all matrix dimensions multiples of the tile width (128, or 64/32 for large K), K·tile ≤ ~256 KB per L2 buffer,
   weights ≤ window size (≤ 1.5 GB), activations/KV fit L2 + DDR, MMALIB accepts the shape.
4. **Verification:** a numpy emulator (see `host/qwen/qemu2.py`, `host/bilge/bilge_q.py`) and a float reference; compare token agreement / cosine against the board.

## Not supported (needs new kernels)
MoE, state-space models (Mamba/RWKV), sliding-window or multi-latent attention, vision encoders, models over 1.5 GB of INT8 weights.
