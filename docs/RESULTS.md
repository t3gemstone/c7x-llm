# Results (T3 Gemstone O1, one C7x core @ ~1 GHz)

## Qwen2.5-0.5B decode (greedy, short contexts)
| Step | cycles/token |
|---|---|
| first working engine | 95 M (10.5 tok/s) |
| + vectorised SiLU·up | 72 M |
| + vectorised norm / quantisation | 65.5 M ≈ 15 tok/s |

Breakdown now: GEMM+DMA ≈ 52 M (DDR floor ≈ 46 M), attention ≈ 4.5 M, norm/quant ≈ 2.4 M, rest ≈ 6 M.
Accuracy on 16 held-out text chunks × 8 cut points: top-1 agreement with the float model 119/128 (93 %), C7x token within float top-5: 99 %.
**Long outputs (2026-12-22):** attention was scalar code and grew with the position: 200 generated tokens took 26 s (attention 14.3 G cycles of 26.3 G).
With vectorised attention (`__float8` dot products, softmax and V accumulation) the same run needs 2.2 G cycles of attention, 15 s in total
(≈ 75 M cycles/token on average over 200 tokens). The more exact vector exp changes near-ties, so some greedy continuations differ;
held-out accuracy went to 121/128 (94.5 %), top-5 128/128.
INT4 weights were prototyped (unpack kernel 14 B/cycle) but give no speed-up in the current compute-bound kernel and lose quality; not shipped.

**Board tool (2026-12-23):** `c7x-llm run` on the board (tokenizer in Python on the A53, 4 tokens per RPMsg call so that the answer is printed
as it comes) gives 13.1 tok/s for Qwen2.5-0.5B-Instruct (13.3 with 100 tokens per call) and 5.4 tok/s for Qwen2.5-1.5B-Instruct.

## Qwen2.5-1.5B-Instruct (2026-12-22, carveout 1536 MB)
Blob 1477 MB (28 layers, hidden 1536, FFN 8960, 12/2 heads × 128). Packing: 31 min, 15.7 GB RAM on the host (the release blob: 10.8 GB peak, see `qwen2.5-1.5b-instruct_pack.log`).
Decode: 182 M cycles/token ≈ 5.5 tok/s (100 tokens; weights GEMM+DMA 160 M, DDR floor 1477 MB / 10.3 GB/s ≈ 143 M), prefill ≈ 152 M cycles/token.
Layer 0 on the board equals the numpy reference of the blob (differences ~1e-7). Accuracy: emulator 40/42 next-token agreement with float;
board 27/32 (84 %) on 4 held-out chunks × 8 cut points, C7x token within float top-5 31/32.
Answers in English are good; in Turkish they are fluent but often wrong in content. The float (bf16) model gives the same kind of Turkish answers,
so this is the model, not the quantisation.

## llama.cpp on the A53 (same model, 4 threads, `-mcpu=cortex-a53`)
Q4_0: 2.5 tok/s generation, 3.1 tok/s prompt; Q8_0: 3.8 / 3.4 tok/s.

## Bilge-embedding-1B
cos(C7x, float) 0.994–0.997 on the README examples; paraphrase/unrelated pair 0.84/0.20 (model card, bf16 GPU: 0.855/0.208).
Time (2026-12-23): 16 tokens 0.16–0.19 s, 19–27 tokens 0.19–0.23 s, 64 tokens 0.50–0.53 s, 128 tokens 1.13–1.20 s
(first version: 0.34 / 0.46–0.61 / 1.6 / 3.9 s). What changed: the GEMM output is dequantised with vector code (the scalar loop took ~236 M of the
~330 M cycles per 16-row block), the weights stream once per 32-row pass (MMALIB M=32; M=16 for up to 16 rows; 973 MB ≈ 100 M cycles of DMA),
the MMALIB handles (456 B each) live in L2, and attention uses K transposed with 4 queries x 32 keys per step (N=128: 1454 -> 379 M cycles).
At N=128: linear 616 M cycles (GEMM 314, dequantisation 210, DMA wait 60), attention 379, norm/quantisation 155. The 16- and 32-row passes
give identical outputs. GEMM time differs by up to ~30 % between builds of the same source (code placement), hence the ranges.

## Two C7x cores: DDR bandwidth (2026-12-22, `board/dma_bench.py`)
DDR -> L2 with the DRU, one transfer in flight, 10 GB per core and shape; core 0 reads window+0, core 1 window+512 MB:

| transfer shape | core 0 alone | core 1 alone | both at the same time |
|---|---|---|---|
| 128 B x 2048 rows (weight tile, 256 KB) | 9.94 GB/s | 9.94 GB/s | 5.08 + 5.08 = 10.16 GB/s |
| 4 KB x 64 rows (256 KB) | 9.94 | 9.94 | 5.11 + 5.14 = 10.24 |
| 32 KB x 32 rows (1 MB) | 10.38 | 10.38 | 5.17 + 5.37 = 10.54 |

One core already uses almost all of the DDR bandwidth the C7x side gets (~10.2–10.5 GB/s); a second core only shares it.
Same Qwen2.5-0.5B-Instruct prompt (5 tokens, 12 generated) on both cores: identical tokens; alone 1.07 s each,
both at the same time 1.76 s each (two independent sessions: +22 % total throughput, each session 1.6x slower).
Consequence: splitting one decoder model across the two cores can give at most ~1.3x (498 MB / 10.3 GB/s = 48 ms vs 65 ms now),
which is also reachable on one core by better DMA/compute overlap. Data-parallel encoder work (Bilge, compute-bound per 32-row pass)
is the case where the second core can help; not implemented.

Caveats: measurements are single-run, short contexts (Qwen ≤ 127 tokens measured), calibration sets are small, the TI SDK/MMALIB versions are fixed to 11.00.00.xx.
