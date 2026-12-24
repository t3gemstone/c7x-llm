# Architecture

**Data path.** The A53 writes an INT8 weight blob into a reserved DDR window through `/dev/mem`. The C7x sees it at virtual
`0x120000000` (own MMU region). For every matrix–vector/matrix–matrix product the firmware streams 128-column weight tiles
(`[K rows int8][4 rows f32 per-column scale][1 row shift]`) with the DRU DMA (direct TR, 2D sync, configure → trigger → wait on EFR → deconfigure
for every transfer) into two L2 buffers (double buffering) and calls the MMALIB INT8 GEMM `MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX`.
DDR → L2 measured about 10.6 GB/s (the DDR is the ceiling), so decode speed is bound by model bytes per token.

**Numerics.** INT8 weights (per output channel), INT8 activations (per token, dynamic), SmoothQuant (α = 0.7) folded into the norm gammas /
projection rows, INT8 GEMM outputs with one calibrated power-of-two shift per output tile, float32 for norms, RoPE, attention, softmax, SiLU,
residual stream. Decoder: INT8 tied embedding as lm_head with float re-rank of the top-32 candidates.

**Engine.** `firmware/llm_engine.c`: one FreeRTOS task, polls the weight window for a blob header magic (`LLM1` decoder, `ENC1` encoder).
RPMsg service `llm.engine` (commands: 0 reset, 1 feed tokens, 2 generate, 3 embed, 9 rescan the window) is handled by that task.
A `/dev/mem` mailbox remains for debugging. The decoder takes its dimensions from the blob header (v2: layers, hidden, FFN, heads, KV heads,
head dim, vocab, RoPE theta, RMSNorm epsilon); v1 blobs (Qwen2.5-0.5B, older packer) still load. Attention streams K and V from the DDR
cache through L2 in chunks (768 KB each), so the context does not depend on the L2 size. Intrinsics (`__float8`) are used explicitly for hot float loops because the compiler does not auto-vectorise them.

**Memory map (C7x virtual).** L2 SRAM `0x7E000000` (2 MB, all buffers hand-placed), weights window `0x120000000` (1.5 GB mapped), KV cache in local heap `0x10A000000` (96 MB).
Never touch `0x110000000…` (the second C7x core).

## Second C7x core (experimental)
The same `llm_engine.c` builds for C7x_2 (core `c71_1`, `BUILD_C75X_2`): its own L2 (`0x7E200000`), KV cache in its own heap
(`0x11A000000` -> phys `0x89A000000`), its own mailbox (window + `0x88000`), and the same weight window. Build it with
`task firmware:build` (default CORES="c7x_1 c7x_2 mcu2_0"). The Debian package `t3-c7x-llm-firmware` (`task firmware:deploy` builds and installs it)
puts both builds and the main R5F firmware of the same SDK under `/lib/firmware/c7x-llm/` and selects them with a device-tree overlay
(`firmware-name`) instead of the `j722s-*-fw` links of the board image; its `c7x-llm` command takes a free core by itself.
Clients pick the core with `C7X_CORE=0|1`; `board/c7x_dev.py` finds the right `/dev/rpmsgN` (the numbering changes between boots).
Both cores decode correctly at the same time from the same weights, but they share ~10.3 GB/s of DDR bandwidth (see RESULTS.md).
The encoder path uses fixed scratch areas in the weight window, so it must not run on both cores at once yet.
