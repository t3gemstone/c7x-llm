# Batched prefill and shared KV attention

The default serial feed uses RPMsg command 1. With matching firmware, choose one option per run.

| Option | Command | Maximum rows | Behavior |
|---|---:|---:|---|
| `--prefill4` | 11 | 4 | Batch the projection layers |
| `--prefill8` | 12 | 8 | Allow groups of eight |
| `--prefill16` | 13 | 16 | Report full groups of 16 in reply word 1 |
| `--prefill-attn` | 14 | 16 | Report rows using shared attention in reply word 1 |

Each group comes from one prompt. The CLI sends up to 100 tokens per request. For each request the decoder takes the largest supported group, then smaller groups and a serial tail. For example, 31 tokens can use 16 + 8 + 4 + 1 + 1 + 1. Only the last row per request computes logits. The model format and weight layout are unchanged.

Each layer reuses weight tiles across rows with individual activation scales. Residual and projection storage needs `rows * (D + QKV) * 4` bytes within 128 KiB. Quantized D and FF inputs must fit 16 KiB and 144 KiB respectively. Gate/up output must fit 1 MiB. At 16 rows Qwen2.5-0.5B needs 128 KiB for residuals and projections. The 1.5B model would need 224 KiB and falls back to eight rows.

Command 14 writes the K/V rows for the group before reading the prefix once per layer. Each pair of queries shares the earlier prefix. Only the second query uses the extra key and value. The softmax lengths remain separate. For head widths other than 64 or prefixes exceeding one KV chunk, attention runs in the existing row order. Qwen2.5-1.5B uses 128-wide heads.

## Reproduction

Build and install the firmware and CLI from this branch following [setup](SETUP.md). Copy both benchmark scripts from `board/` to the model directory on the board. Run there with the matching tokenizer and both cores idle. Loading a model replaces the current weights. Use a 1536 MB weights window for the 1.5B test.

```sh
sudo c7x-llm load ./qwen2.5-0.5b-instruct_c7x.bin
sudo python3 bench_prefill.py --repeat 3 16 100 250
sudo python3 bench_prefill.py --attention --split 31 1 2 3 7 15 18 20 24 32 65
sudo python3 bench_prefill.py --attention 101 102 103 512
sudo python3 bench_prefill_chat.py 0.5 > chat05.jsonl

sudo c7x-llm load ./qwen2.5-1.5b-instruct_c7x.bin
sudo python3 bench_prefill_chat.py 1.5 > chat15.jsonl
```

The first script measures feed calls alone and compares up to eight output IDs. The second consolidates the on-board chat workloads. It checks generated IDs and emits one JSON record per turn. All times are seconds. `pref` includes tokenization, reset and feed. `first` ends at the first nonempty chunk (up to four tokens). `total` covers the entire Chat.ask call including decode. Loading, process startup, SSH and terminal rendering are excluded.

## Gemstone O1 results

Qwen2.5 Instruct INT8, 1024-token context, 1536 MB weights window, experimental firmware 0.1.2+testpfattn2. The serial reference uses the same firmware. The board CLI also had input and interrupt fixes. The benchmark used noninteractive 100-token requests. The CLI changes for those fixes are separate.

| Model and method | Before decode, 100 inputs | First chunk | Total, 100 in / 128 out | Decode tokens/s | 100 short turns, sum | 895 in / 128 out | Two cores | Suite total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5B serial | 5.056 | 5.350 | 15.304 | 12.491 | 180.79 | 103.01 | 24.02 | 402.92 |
| 0.5B batch 8 | 1.614 | 1.908 | 11.862 | 12.492 | 86.17 | 72.50 | 17.74 | 247.96 |
| 0.5B batch 16 | 1.374 | 1.668 | 11.624 | 12.490 | 81.31 | 70.38 | 17.34 | 239.02 |
| 0.5B shared | 1.130 | 1.424 | 11.381 | 12.488 | 79.03 | 52.35 | 17.12 | 217.33 |
| 1.5B serial | 15.490 | 16.254 | 41.246 | 4.970 | 552.68 | 239.88 | 71.76 | 1135.17 |
| 1.5B batch 8 | 3.743 | 4.506 | 29.491 | 4.971 | 228.92 | 135.15 | 49.12 | 601.18 |

- Each model used 100 unique prompts from ten templates with up to eight output tokens. Longer inputs used synthetic padding and a fixed 128 output tokens with early termination disabled.
- Single-core runs used core 1. For the 100-input test and simultaneous requests on cores 0 and 1, report the median of three trials. Decode throughput is total tokens divided by total generation time. The 895-input boundary case ran once per method followed by a fresh chat. One position is reserved by the engine.
- Sum all trials including recovery. Count the slower request of each concurrent pair once. The resulting reduction depends on the workload mix.
- The 444 runs on 0.5B and 222 on 1.5B matched their serial references in 111 groups per model (1,903 and 1,898 reference tokens). Batch 4 was tested separately. A partial SSH-interrupted run was discarded and repeated.
- The experimental image adds 793,044 allocated ELF section bytes per core versus stock v0.1.2. This covers the whole build. Runtime peak memory and power were not measured.

### Open observation

In a separate earlier 512-token microbenchmark, command 13 reported an unexpected position on the second 100-token request. A standalone retry and a repeat of the sequence passed. The cause is unknown. The feed benchmark retains its position check.
