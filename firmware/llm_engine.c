/*
 * T3 Foundation Gemstone Project [t3gemstone.org]
 * Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
 * SPDX-License-Identifier: Apache-2.0
 */
/*
 * LLM inference engine on C7x (C7524 + MMA): Qwen2-family decoders (dimensions read from the blob header; tested with
 * Qwen2.5-0.5B and Qwen2.5-1.5B), INT8 weights (SmoothQuant), INT8 activations,
 * weights streamed from DDR to L2 by DRU DMA (double buffered), MMALIB INT8 GEMM per 128-column tile,
 * float32 for norms / RoPE / attention / softmax / SiLU / residual. Greedy decoding.
 * Control: mailbox in the shared weight window (A53 writes through /dev/mem).
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <c7x.h>
#include <mmalib.h>
#include <utils/rtos/include/app_rtos.h>
#include <utils/console_io/include/app_log.h>
#include <utils/timer/include/app_timer.h>
#include "ipc_trace.h"
#include <utils/udma/include/app_udma.h>
#include <utils/udma/include/app_udma_utils.h>
#include <drivers/dmautils/dmautils.h>
#include <kernel/dpl/CacheP.h>
#include <utils/remote_service/include/app_remote_service.h>

typedef struct {
    uint64_t ringMem; uint64_t reserved[15]; uint64_t responseRingMem; uint64_t tdRingMem;
    volatile uint64_t *swTriggerPointer; uint64_t waitWord; uint32_t druChannelId;
} EngChCtx;
typedef struct { uint16_t blkIdx[32]; EngChCtx *channelContext[32]; } EngCtx;

/* per-core addresses: the same source builds for C7x_1 (c71_0) and C7x_2 (c71_1, BUILD_C75X_2) */
#ifdef BUILD_C75X_2
#define CORE_TAG  "c7x_2"
#define L2_ADDR   0x7E200000ull                          /* C7x_2 L2 SRAM */
#define KV_ADDR   0x11A000000ull                         /* inside DDR_C7X_2_LOCAL_HEAP (phys 0x89A000000) */
#define MB_OFF    0x88000ull
#else
#define CORE_TAG  "c7x_1"
#define L2_ADDR   0x7E000000ull                          /* C7x_1 L2 SRAM */
#define KV_ADDR   0x10A000000ull                         /* inside DDR_C7X_1_LOCAL_HEAP (phys 0x88A000000) */
#define MB_OFF    0x80000ull
#endif
#define BLOB      ((uint8_t *)0x120000000ull)          /* weights window (phys 0x8A0000000) */
#define MAILBOX   ((volatile uint32_t *)(0x120000000ull + MB_OFF))
#define L2B       ((uint8_t *)L2_ADDR)
#define KVBASE    ((uint8_t *)KV_ADDR)                  /* cacheable local heap, float32 KV cache */
#define WIN_SIZE  0x60000000ull                         /* weights window mapped in the MMU: 1.5 GB (the Linux carveout may be smaller: the loader checks) */
#define WIN_PHYS  0x780000000ull                         /* DRU: physical = virtual + WIN_PHYS inside the window */
#define KV_BYTES  0x6000000ull                           /* KV cache room after KV_ADDR (96 MB, to the end of the local heap) */
/* model limits (the actual dimensions come from the blob header) */
#define MAX_L     64u
#define MAX_D     2048u
#define MAX_FF    12288u
#define MAX_QKV   3072u
#define TMAX_MAX  1024u                                  /* context length (lowered automatically if the KV cache would not fit) */

/* L2 layout (decoder) */
#define L2_A      (L2B + 0x00000)                        /* int8 activation vector (<= MAX_FF) */
#define L2_C8     (L2B + 0x03000)                        /* GEMM tile output (128 B) */
#define F_X       ((float *)(L2B + 0x04000))             /* residual (<= MAX_D) */
#define F_H       ((float *)(L2B + 0x06000))             /* normed residual (<= MAX_D) */
#define F_QKV     ((float *)(L2B + 0x08000))             /* q|k|v (<= MAX_QKV) */
#define F_ATT     ((float *)(L2B + 0x0B000))             /* attention output (<= MAX_D) */
#define F_ACT     ((float *)(L2B + 0x0D000))             /* SiLU(gate)*up (<= MAX_FF) */
#define F_Y       ((float *)(L2B + 0x19000))             /* linear outputs (<= 2*MAX_FF) */
#define F_P       ((float *)(L2B + 0x31000))             /* attention probabilities [head][t] */
#define F_P_FLOATS 32768u
#define L2_PAR    (L2B + 0x51000)                        /* layer params: qkv bias, 2 norm weights (<= 28 KB) */
#define L2_BUF0   (L2B + 0x58000)                        /* weight tiles, double buffered | K and V chunks during attention */
#define L2_BUFSZ  0x188000u
#define L2_KT     L2_BUF0
#define L2_VT     (L2_BUF0 + KV_CHUNK_BYTES)
#define KV_CHUNK_BYTES 0xC4000u
#define L2_CTX    (L2B + 0x1E0000)
#define L2_TR     (L2B + 0x1F0000)

static uint8_t gEngStack[96 * 1024] __attribute__((section(".bss:taskStackSection"))) __attribute__((aligned(8192)));
static uint8_t gHnd[8][16][8192] __attribute__((aligned(128)));
static uint8_t gHndOk[8][16];
static uint64_t gClk = 1000000000ull;
static float gInvFreq[64];
static uint64_t gLayerOff[MAX_L], gEmbOff, gFnOff, gEnd;
/* model dimensions (from the blob header) */
static uint32_t gNL, gD, gFF, gV, gNH, gNKV, gHD, gNbD, gKVD, gQKV, gKvRow, gTmax, gKvCh, gHdrBad;
static float gTheta, gEps, gAttScale;
static uint64_t gPh[8], gAt[6];
static uint32_t gEncMode, gHdrOk; static int encEmbed(uint32_t N);
static void *gCtx; static uint8_t *gTr;

/* ---------- DMA ---------- */
static int engDmaInit(void)
{
    DmaUtilsAutoInc3d_InitParam ip; DmaUtilsAutoInc3d_ChannelInitParam cp[1];
    memset(&ip, 0, sizeof(ip)); memset(cp, 0, sizeof(cp));
    gCtx = L2_CTX; gTr = L2_TR;
    ip.coreId = 0; ip.numChannels = 1; ip.contextSize = DmaUtilsAutoInc3d_getContextSize(1); ip.udmaDrvHandle = appUdmaGetObj();
    cp[0].dmaQueNo = 0; cp[0].druOwner = DMAUTILSAUTOINC3D_DRUOWNER_DIRECT_TR;
    return DmaUtilsAutoInc3d_init(gCtx, &ip, cp);
}
/* copy `rows` rows of `rowBytes` bytes (contiguous source) DDR -> L2 */
static uint8_t *gInvDst; static uint32_t gInvLen;
static int engDma2D(const uint8_t *src, uint32_t sstride, uint8_t *dst, uint32_t dstride, uint32_t rowBytes, uint32_t rows, uint32_t invOff, uint32_t invLen)
{
    uint64_t sp = (uint64_t)src, dp = (uint64_t)dst;
    DmaUtilsAutoInc3d_TrPrepareParam tp; DmaUtilsAutoInc3d_TransferProp pr;
    if (sp >= L2_ADDR && sp < L2_ADDR + 0x200000ull) CacheP_wb((void *)src, (rows - 1u) * sstride + rowBytes, CacheP_TYPE_L1D);   /* CPU-written L2 data -> L2 */
    if (sp >= (uint64_t)BLOB && sp < (uint64_t)BLOB + WIN_SIZE) sp += WIN_PHYS;   /* DRU needs the physical address for the weights window */
    if (dp >= (uint64_t)BLOB && dp < (uint64_t)BLOB + WIN_SIZE) dp += WIN_PHYS;
    gInvDst = dst + invOff; gInvLen = invLen;
    memset(&tp, 0, sizeof(tp)); memset(&pr, 0, sizeof(pr));
    pr.syncType = DMAUTILSAUTOINC3D_SYNC_2D; pr.dmaDfmt = DMAUTILSAUTOINC3D_DFMT_NONE;
    pr.circProp.circDir = DMAUTILSAUTOINC3D_CIRCDIR_SRC;
    pr.circProp.addrModeIcnt0 = pr.circProp.addrModeIcnt1 = pr.circProp.addrModeIcnt2 = pr.circProp.addrModeIcnt3 = DMAUTILSAUTOINC3D_ADDR_LINEAR;
    pr.ioPointers.srcPtr = (uint8_t *)sp; pr.ioPointers.dstPtr = (uint8_t *)dp;
    pr.transferDim.sicnt0 = (uint16_t)rowBytes; pr.transferDim.sicnt1 = (uint16_t)rows; pr.transferDim.sicnt2 = 1; pr.transferDim.sicnt3 = 1;
    pr.transferDim.sdim1 = (int32_t)sstride;
    pr.transferDim.dicnt0 = (uint16_t)rowBytes; pr.transferDim.dicnt1 = (uint16_t)rows; pr.transferDim.dicnt2 = 1; pr.transferDim.dicnt3 = 1;
    pr.transferDim.ddim1 = (int32_t)dstride;
    tp.channelId = 0; tp.numTRs = 1; tp.trMem = gTr; tp.trMemSize = DmaUtilsAutoInc3d_getTrMemReq(1);
    if (DmaUtilsAutoInc3d_prepareTr(&tp, &pr) < 0) return -1;
    DmaUtilsAutoInc3d_convertTrVirtToPhyAddr(gCtx, &tp, DMAUTILSAUTOINC3D_ADDRCONVERTMASK_SRCADDR | DMAUTILSAUTOINC3D_ADDRCONVERTMASK_DSTADDR);
    if (DmaUtilsAutoInc3d_configure(gCtx, 0, gTr, 1) != 0) return -2;
    DmaUtilsAutoInc3d_trigger(gCtx, 0);
    return 0;
}
static int engDmaStartI(const uint8_t *src, uint8_t *dst, uint32_t rowBytes, uint32_t rows, uint32_t invOff, uint32_t invLen)
{ return engDma2D(src, rowBytes, dst, rowBytes, rowBytes, rows, invOff, invLen); }
static int engDmaStart(const uint8_t *src, uint8_t *dst, uint32_t rowBytes, uint32_t rows)
{ return engDmaStartI(src, dst, rowBytes, rows, 0, rowBytes * rows); }
static int engDmaWait(void)
{
    EngCtx *c = (EngCtx *)gCtx; uint64_t ww = c->channelContext[0]->waitWord, t0 = __TSC, efr;
    efr = __get_indexed(__EFR, 0);
    while ((efr & ww) != ww) {
        if ((__TSC - t0) > 2000000000ull) { Ipc_Trace_printf("eng: DMA timeout\n"); return -1; }
        efr = __get_indexed(__EFR, 0);
    }
    __set_indexed(__EFCLR, 0, ww);
    DmaUtilsAutoInc3d_deconfigure(gCtx, 0, gTr, 1);
    if (gInvLen) CacheP_inv(gInvDst, gInvLen, CacheP_TYPE_L1D);
    return 0;
}
static void engCopy(const uint8_t *src, uint8_t *dst, uint32_t bytes)    /* bytes multiple of 128 not required: rounded up */
{
    uint32_t rows = (bytes + 127u) / 128u;
    engDmaStart(src, dst, 128u, rows); engDmaWait();
}

/* ---------- GEMM handles per (shape, shift) ---------- */
static inline uint32_t decoderRows(int shape)
{
    return shape < 2 ? 1u : (2u << (shape / 2));
}

static uint8_t *getHandle(int shape, uint32_t sh)
{
    /* Shapes 0/1 are decode, 2/3 have four rows and 4/5 have eight, 6/7 have sixteen. */
    uint32_t K = (shape & 1) ? gFF : gD, N = (shape & 1) ? gNbD : 128u, M = decoderRows(shape);
    if (sh > 15u) sh = 15u;
    if (!gHndOk[shape][sh]) {
        MMALIB_bufParams3D_t a = { MMALIB_INT8, K, M, (int32_t)K, 1, (int32_t)(K * M) };
        MMALIB_bufParams3D_t b = { MMALIB_INT8, N, K, (int32_t)N, 1, (int32_t)(K * N) };
        MMALIB_bufParams3D_t c = { MMALIB_INT8, N, M, (int32_t)N, 1, (int32_t)(N * M) };
        MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_InitArgs ia; MMALIB_STATUS st;
        memset(&ia, 0, sizeof(ia));
        ia.funcStyle = MMALIB_FUNCTION_OPTIMIZED; ia.shift = (int32_t)sh; ia.activationType = MMALIB_SATURATION; ia.pSatMax = 127; ia.pSatMin = -128;
        ia.bTranspose = MMALIB_LINALG_MATRIXMATRIXMULTIPLY_IXX_IXX_OXX_B_NON_TRANSPOSED;
        if ((uint32_t)MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_getHandleSize(&ia) > sizeof(gHnd[0][0])) { Ipc_Trace_printf("eng: gemm handle too large\n"); return NULL; }
        st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init_checkParams(gHnd[shape][sh], &a, &b, &c, &ia);
        if (st == MMALIB_SUCCESS) st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init(gHnd[shape][sh], &a, &b, &c, &ia);
        if (st != MMALIB_SUCCESS) { Ipc_Trace_printf("eng: gemm init shape %d shift %u status %d\n", shape, (unsigned)sh, (int)st); return NULL; }
        gHndOk[shape][sh] = 1;
    }
    return gHnd[shape][sh];
}

static void deqRow(const int8_t *restrict o8, const float *restrict b, float sc, float *restrict dst, uint32_t n, int add)
{
    uint32_t c; __float8 vs = (__float8)(sc);
    if (add) for (c = 0; c < n; c += 8) *(__float8 *)(dst + c) += __convert_float8(__convert_int8(*(const char8 *)(o8 + c))) * vs * *(const __float8 *)(b + c);
    else     for (c = 0; c < n; c += 8) *(__float8 *)(dst + c)  = __convert_float8(__convert_int8(*(const char8 *)(o8 + c))) * vs * *(const __float8 *)(b + c);
}
/* y[N] (float) = dequant(A8 * W) ; W = tiled blob: nb tiles of (K+5) rows x nblk bytes: [K rows int8][4 rows: float b[nblk]][1 row: shift in byte 0] */
static int engLinearRows(int shape, const int8_t *A, const float *scales, const uint8_t *W, uint32_t K, uint32_t N, uint32_t nblk, float *outF)
{
    uint32_t nb = N / nblk, tileBytes = (K + 5u) * nblk, j, c;
    uint8_t *buf[2]; uint64_t t0 = __TSC;
    buf[0] = L2_BUF0; buf[1] = L2_BUF0 + tileBytes;
    if (engDmaStartI(W, buf[0], nblk, K + 5u, K * nblk, 5u * nblk)) return -1;
    for (j = 0; j < nb; j++) {
        uint8_t *t; uint32_t sh; uint8_t *h; float scale; const float *b;
        if (engDmaWait()) return -2;
        if (j + 1 < nb) { if (engDmaStartI(W + (size_t)(j + 1) * tileBytes, buf[(j + 1) & 1], nblk, K + 5u, K * nblk, 5u * nblk)) return -3; }
        t = buf[j & 1]; sh = t[(size_t)(K + 4u) * nblk];
        h = getHandle(shape, sh);
        if (!h) { if (j + 1 < nb) engDmaWait(); return -4; }
        MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_exec(h, A, t, L2_C8);
        b = (const float *)(t + (size_t)K * nblk);
        if (shape >= 2) {
            uint32_t r;
            for (r = 0; r < decoderRows(shape); r++) {
                scale = scales[r] * (float)(1u << (sh > 15u ? 15u : sh));
                deqRow((const int8_t *)L2_C8 + r * nblk, b, scale, outF + r * N + j * nblk, nblk, 0);
            }
            continue;
        }
        scale = scales[0] * (float)(1u << (sh > 15u ? 15u : sh));
        for (c = 0; c < nblk; c++) outF[j * nblk + c] = (float)((int8_t *)L2_C8)[c] * scale * b[c];
    }
    gPh[0] += __TSC - t0;
    return 0;
}

static int engLinear(int shape, const int8_t *A, float sa, const uint8_t *W, uint32_t K, uint32_t N, uint32_t nblk, float *outF)
{
    return engLinearRows(shape, A, &sa, W, K, N, nblk, outF);
}

/* ---------- float helpers ---------- */
/* vector SiLU*up: act[i] = g*u/(1+exp(-g)), 8 floats at a time; n multiple of 8, 32-byte aligned */
static void siluMulVec(const float *g, const float *u, float *out, uint32_t n)
{
    uint32_t i;
    const __float8 vlog2e = (__float8)(1.4426950409f), vmagic = (__float8)(12582912.0f), vone = (__float8)(1.0f), vtwo = (__float8)(2.0f);
    const __float8 c1 = (__float8)(0.6931472f), c2 = (__float8)(0.2402265f), c3 = (__float8)(0.0555041f), c4 = (__float8)(0.0096181f), c5 = (__float8)(0.0013333f);
    const __float8 lo = (__float8)(-80.0f), hi = (__float8)(80.0f);
    for (i = 0; i < n; i += 8) {
        __float8 x = *(const __float8 *)(g + i), uu = *(const __float8 *)(u + i), z, t, r, f, e, d, rc; __int8 ni;
        z = -x; z = __max(z, lo); z = __min(z, hi);                      /* z = -g clamped */
        t = z * vlog2e; r = (t + vmagic) - vmagic;                        /* round to integer */
        f = t - r;                                                        /* [-0.5,0.5] */
        ni = __float_to_int(r);
        e = vone + f * (c1 + f * (c2 + f * (c3 + f * (c4 + f * c5))));
        e = __as_float8((__as_int8(e)) + (ni << 23));                     /* * 2^n */
        d = vone + e;
        rc = __recip(d); rc = rc * (vtwo - d * rc); rc = rc * (vtwo - d * rc);
        *(__float8 *)(out + i) = x * uu * rc;
    }
}
static float quantVec(const float *x, uint32_t n, int8_t *a8)      /* n multiple of 8; returns scale sa (x ~= a8*sa) */
{
    uint32_t i; float sa, inv, mxs[8]; __float8 vm = (__float8)(0.0f), vinv;
    for (i = 0; i < n; i += 8) { __float8 v = *(const __float8 *)(x + i); vm = __max(vm, __max(v, -v)); }
    *(__float8 *)mxs = vm; sa = mxs[0];
    for (i = 1; i < 8; i++) if (mxs[i] > sa) sa = mxs[i];
    sa = sa / 127.0f; if (sa < 1e-12f) sa = 1e-12f; inv = 1.0f / sa; vinv = (__float8)(inv);
    for (i = 0; i < n; i += 8) {
        __float8 v = *(const __float8 *)(x + i) * vinv;
        *(char8 *)(a8 + i) = __convert_char8(__float_to_int(v));    /* truncates toward zero */
    }
    return sa;
}
static void rmsnorm(const float *x, const float *w, float *out, uint32_t n)       /* n multiple of 8 */
{
    uint32_t i; float ss, inv, t[8]; __float8 acc = (__float8)(0.0f), vi;
    for (i = 0; i < n; i += 8) { __float8 v = *(const __float8 *)(x + i); acc += v * v; }
    *(__float8 *)t = acc; ss = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    inv = 1.0f / sqrtf(ss / (float)n + gEps); vi = (__float8)(inv);
    for (i = 0; i < n; i += 8) *(__float8 *)(out + i) = *(const __float8 *)(x + i) * vi * *(const __float8 *)(w + i);
}

static volatile int gDbg;      /* 1: dump intermediates of the first forward call to mailbox words 2000.. */
static void dbgDump(uint32_t slot, const float *p, uint32_t n)
{
    volatile uint32_t *mb = MAILBOX + 2000u + slot * 16u; uint32_t i; union { float f; uint32_t u; } v;
    if (!gDbg) return;
    for (i = 0; i < n && i < 16u; i++) { v.f = p[i]; mb[i] = v.u; }
}
/* ---------- attention of the current token over positions 0..pos (K/V streamed from the DDR cache in chunks) ----------
 * vectorised: head dim multiple of 64, all rows 32-byte aligned; F_P rows (stride gTmax, multiple of 8) are padded to 8 */
static inline float hsum8(__float8 v) { float t[8] __attribute__((aligned(32))); *(__float8 *)t = v; return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }
static inline void causalSoftmax(float *sc, uint32_t T)
{
    const uint32_t T8 = (T + 7u) & ~7u;
    uint32_t t;
    const __float8 vlog2e = (__float8)(1.4426950409f), vmagic = (__float8)(12582912.0f), vone = (__float8)(1.0f);
    const __float8 c1 = (__float8)(0.6931472f), c2 = (__float8)(0.2402265f), c3 = (__float8)(0.0555041f), c4 = (__float8)(0.0096181f), c5 = (__float8)(0.0013333f);
    const __float8 lo = (__float8)(-80.0f);
    float mx, inv; __float8 vm = (__float8)(-1e30f), vs = (__float8)(0.0f), vmx;
    for (t = T; t < T8; t++) sc[t] = -1e30f;         /* padding -> exp ~ 0 */
    for (t = 0; t < T8; t += 8) vm = __max(vm, *(const __float8 *)(sc + t));
    { float m8[8]; uint32_t k; *(__float8 *)m8 = vm; mx = m8[0]; for (k = 1; k < 8; k++) if (m8[k] > mx) mx = m8[k]; }
    vmx = (__float8)(mx);
    for (t = 0; t < T8; t += 8) {
        __float8 z = *(const __float8 *)(sc + t) - vmx, tt, r, f, e; __int8 ni;
        z = __max(z, lo); tt = z * vlog2e; r = (tt + vmagic) - vmagic; f = tt - r; ni = __float_to_int(r);
        e = vone + f * (c1 + f * (c2 + f * (c3 + f * (c4 + f * c5))));
        e = __as_float8((__as_int8(e)) + (ni << 23));
        *(__float8 *)(sc + t) = e; vs += e;
    }
    inv = 1.0f / hsum8(vs); vmx = (__float8)(inv);
    for (t = 0; t < T8; t += 8) *(__float8 *)(sc + t) = *(const __float8 *)(sc + t) * vmx;
}
static void engAttention(uint32_t l, uint32_t pos)
{
    const uint32_t T = pos + 1u, HD = gHD, KVD = gKVD, grp = gNH / gNKV;
    const uint8_t *kSrc = KVBASE + (size_t)l * 2u * gTmax * gKvRow, *vSrc = kSrc + (size_t)gTmax * gKvRow;
    uint32_t c0, cn, h, t, i; uint64_t t0;
    for (c0 = 0; c0 < T; c0 += gKvCh) {                  /* scores q.k / sqrt(hd) */
        cn = T - c0 < gKvCh ? T - c0 : gKvCh;
        t0 = __TSC; engDmaStart(kSrc + (size_t)c0 * gKvRow, L2_KT, gKvRow, cn); engDmaWait(); gPh[6] += __TSC - t0;
        t0 = __TSC;
        for (h = 0; h < gNH; h++) {
            const float *q = F_QKV + h * HD, *Kt = (const float *)L2_KT + (h / grp) * HD; float *sc = F_P + (size_t)h * gTmax + c0;
            for (t = 0; t < cn; t++) {
                const float *k = Kt + (size_t)t * KVD; __float8 a0 = (__float8)(0.0f), a1 = (__float8)(0.0f);
                for (i = 0; i < HD; i += 16) { a0 += *(const __float8 *)(q + i) * *(const __float8 *)(k + i); a1 += *(const __float8 *)(q + i + 8) * *(const __float8 *)(k + i + 8); }
                sc[t] = hsum8(a0 + a1) * gAttScale;
            }
        }
        gPh[1] += __TSC - t0;
    }
    t0 = __TSC;
    for (h = 0; h < gNH; h++) {                          /* softmax (vector exp, same polynomial as siluMulVec) */
        causalSoftmax(F_P + (size_t)h * gTmax, T);
    }
    for (i = 0; i < gD; i += 8) *(__float8 *)(F_ATT + i) = (__float8)(0.0f);
    gPh[1] += __TSC - t0;
    for (c0 = 0; c0 < T; c0 += gKvCh) {                  /* weighted sum of V, 64 outputs kept in registers */
        cn = T - c0 < gKvCh ? T - c0 : gKvCh;
        t0 = __TSC; engDmaStart(vSrc + (size_t)c0 * gKvRow, L2_VT, gKvRow, cn); engDmaWait(); gPh[6] += __TSC - t0;
        t0 = __TSC;
        for (h = 0; h < gNH; h++) {
            const float *p = F_P + (size_t)h * gTmax + c0; uint32_t ib;
            for (ib = 0; ib < HD; ib += 64u) {
                const float *Vt = (const float *)L2_VT + (h / grp) * HD + ib; float *o = F_ATT + h * HD + ib;
                __float8 a0 = *(__float8 *)(o + 0), a1 = *(__float8 *)(o + 8), a2 = *(__float8 *)(o + 16), a3 = *(__float8 *)(o + 24),
                         a4 = *(__float8 *)(o + 32), a5 = *(__float8 *)(o + 40), a6 = *(__float8 *)(o + 48), a7 = *(__float8 *)(o + 56);
                for (t = 0; t < cn; t++) {
                    const float *v = Vt + (size_t)t * KVD; __float8 pv = (__float8)(p[t]);
                    a0 += pv * *(const __float8 *)(v + 0);  a1 += pv * *(const __float8 *)(v + 8);  a2 += pv * *(const __float8 *)(v + 16); a3 += pv * *(const __float8 *)(v + 24);
                    a4 += pv * *(const __float8 *)(v + 32); a5 += pv * *(const __float8 *)(v + 40); a6 += pv * *(const __float8 *)(v + 48); a7 += pv * *(const __float8 *)(v + 56);
                }
                *(__float8 *)(o + 0) = a0; *(__float8 *)(o + 8) = a1; *(__float8 *)(o + 16) = a2; *(__float8 *)(o + 24) = a3;
                *(__float8 *)(o + 32) = a4; *(__float8 *)(o + 40) = a5; *(__float8 *)(o + 48) = a6; *(__float8 *)(o + 56) = a7;
            }
        }
        gPh[1] += __TSC - t0;
    }
}

static void appendKV(float *qkv, uint32_t l, uint32_t pos, const float *bias, const float *cosv, const float *sinv)
{
    const uint32_t D = gD, HD = gHD, KVD = gKVD, QKV = gQKV, half = gHD / 2u;
    uint32_t i, h;
    uint64_t t0;
    t0 = __TSC;
    for (i = 0; i < QKV; i++) qkv[i] += bias[i];
    for (h = 0; h < gNH + gNKV; h++) {                   /* RoPE (rotate_half) on q and k */
        float *p = qkv + h * HD;
        for (i = 0; i < half; i++) { float x0 = p[i], x1 = p[i + half]; p[i] = x0 * cosv[i] - x1 * sinv[i]; p[i + half] = x1 * cosv[i] + x0 * sinv[i]; }
    }
    {   /* append k,v to the KV cache (DDR) */
        float *kd = (float *)(KVBASE + ((size_t)l * 2u * gTmax + pos) * gKvRow), *vd = (float *)(KVBASE + (((size_t)l * 2u + 1u) * gTmax + pos) * gKvRow);
        for (i = 0; i < KVD; i++) { kd[i] = qkv[D + i]; vd[i] = qkv[D + KVD + i]; }
        CacheP_wbInv(kd, gKvRow, CacheP_TYPE_L1D); CacheP_wbInv(vd, gKvRow, CacheP_TYPE_L1D);
    }
    gPh[4] += __TSC - t0;
}

static void appendAndAttend(uint32_t l, uint32_t pos, const float *bias, const float *cosv, const float *sinv)
{
    appendKV(F_QKV, l, pos, bias, cosv, sinv);
    engAttention(l, pos);
}

static void engHead(uint32_t *outTok, float *outScore)
{
    const uint32_t D = gD;
    const size_t tD = (size_t)(D + 5u) * 128u;
    uint32_t i, c;
    uint64_t t0;
    int8_t *A = (int8_t *)L2_A;
    float sa;
    /* final norm + lm_head (tied embedding, int8 tiles) */
    {
        const float *fn = (const float *)(BLOB + gFnOff); float *xf = F_H, *xn = F_ATT; int8_t *Aq = A; uint32_t nb = gV / 128u, j, ncand = 0, minI = 0, k;
        float candS[32]; uint32_t candI[32];
        uint8_t *buf[2]; uint32_t tileBytes = (uint32_t)tD;
        t0 = __TSC;
        for (i = 0; i < D; i++) xn[i] = fn[i];               /* final norm weights (non-cached DDR) */
        {   float ss = 0.f, inv; for (i = 0; i < D; i++) ss += F_X[i] * F_X[i]; inv = 1.0f / sqrtf(ss / (float)D + gEps);
            for (i = 0; i < D; i++) xf[i] = F_X[i] * inv * xn[i]; }
        dbgDump(12, xf, 16);
        sa = quantVec(xf, D, Aq); gPh[3] += __TSC - t0;
        t0 = __TSC;
        buf[0] = L2_BUF0; buf[1] = L2_BUF0 + tileBytes;
        engDmaStartI(BLOB + gEmbOff, buf[0], 128u, D + 5u, D * 128u, 5u * 128u);
        for (j = 0; j < nb; j++) {
            uint8_t *tl; uint32_t sh; uint8_t *hd; float scale; const float *b;
            engDmaWait();
            if (j + 1 < nb) engDmaStartI(BLOB + gEmbOff + (size_t)(j + 1) * tileBytes, buf[(j + 1) & 1], 128u, D + 5u, D * 128u, 5u * 128u);
            tl = buf[j & 1]; sh = tl[(size_t)(D + 4u) * 128u];
            hd = getHandle(0, sh);
            MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_exec(hd, Aq, tl, L2_C8);
            scale = sa * (float)(1u << (sh > 15u ? 15u : sh)); b = (const float *)(tl + (size_t)D * 128u);
            for (c = 0; c < 128; c++) {
                float s = (float)((int8_t *)L2_C8)[c] * scale * b[c];
                if (ncand < 32u) { candS[ncand] = s; candI[ncand] = j * 128u + c; ncand++; if (ncand == 32u) { minI = 0; for (k = 1; k < 32; k++) if (candS[k] < candS[minI]) minI = k; } }
                else if (s > candS[minI]) { candS[minI] = s; candI[minI] = j * 128u + c; minI = 0; for (k = 1; k < 32; k++) if (candS[k] < candS[minI]) minI = k; }
            }
        }
        gPh[0] += __TSC - t0;
        /* rerank candidates with float hidden state against the int8 embedding rows */
        t0 = __TSC;
        {
            float best = -1e30f; uint32_t bi = candI[0];
            for (k = 0; k < 32; k++) {
                uint32_t id = candI[k], tile = id / 128u, col = id % 128u; const uint8_t *tb = BLOB + gEmbOff + (size_t)tile * tileBytes; float acc = 0.f, b;
                for (i = 0; i < D; i++) acc += xf[i] * (float)(int8_t)tb[(size_t)i * 128u + col];
                b = ((const float *)(tb + (size_t)D * 128u))[col]; acc *= b;
                if (acc > best) { best = acc; bi = id; }
            }
            *outTok = bi; *outScore = best;
        }
        gPh[7] += __TSC - t0;
    }
}

/* ---------- one decode step ---------- */
static void engForward(uint32_t token, uint32_t pos, int wantLogits, uint32_t *outTok, float *outScore)
{
    const uint32_t D = gD, FF = gFF, KVD = gKVD, QKV = gQKV, half = gHD / 2u;
    const size_t tD = (size_t)(D + 5u) * 128u;            /* bytes of one 128-column tile with K = D */
    uint32_t l, i;
    int8_t *A = (int8_t *)L2_A; float sa; float cosv[64], sinv[64];
    uint64_t t0;
    /* embedding input: column `token` of the int8 embed tiles, dequantised */
    {
        uint32_t tile = token / 128u, col = token % 128u; const uint8_t *tb = BLOB + gEmbOff + (size_t)tile * tD;
        float b = ((const float *)(tb + (size_t)D * 128u))[col];
        for (i = 0; i < D; i++) F_X[i] = (float)(int8_t)tb[(size_t)i * 128u + col] * b;
    }
    dbgDump(0, F_X, 16);
    for (i = 0; i < half; i++) { float ang = (float)pos * gInvFreq[i]; cosv[i] = cosf(ang); sinv[i] = sinf(ang); }
    for (l = 0; l < gNL; l++) {
        /* layer = [qkv tiles][o tiles][gate|up tiles][down tiles][qkv bias | norm1 | norm2 (float)] */
        const uint8_t *qkvT = BLOB + gLayerOff[l], *oT = qkvT + (size_t)(QKV / 128u) * tD, *guT = oT + (size_t)(D / 128u) * tD,
                      *dnT = guT + (size_t)(2u * FF / 128u) * tD;
        const uint8_t *parG = dnT + (size_t)(D / gNbD) * (FF + 5u) * gNbD;
        const float *bias, *n1, *n2;
        engCopy(parG, L2_PAR, (QKV + 2u * D) * 4u);
        bias = (const float *)L2_PAR; n1 = bias + QKV; n2 = n1 + D;
        /* attention block */
        t0 = __TSC; rmsnorm(F_X, n1, F_H, D); sa = quantVec(F_H, D, A); gPh[3] += __TSC - t0;
        if (l == 0) { dbgDump(1, F_H, 16); }
        engLinear(0, A, sa, qkvT, D, QKV, 128u, F_QKV);
        if (l == 0) { dbgDump(2, F_QKV, 16); dbgDump(3, F_QKV + D, 16); dbgDump(4, F_QKV + D + KVD, 16); }
        appendAndAttend(l, pos, bias, cosv, sinv);
        t0 = __TSC; sa = quantVec(F_ATT, D, A); gPh[3] += __TSC - t0;
        engLinear(0, A, sa, oT, D, D, 128u, F_Y);
        for (i = 0; i < D; i++) F_X[i] += F_Y[i];
        if (l == 0) { dbgDump(5, F_ATT, 16); dbgDump(6, F_X, 16); }
        /* MLP block */
        t0 = __TSC; rmsnorm(F_X, n2, F_H, D); sa = quantVec(F_H, D, A); gPh[3] += __TSC - t0;
        engLinear(0, A, sa, guT, D, 2u * FF, 128u, F_Y);
        t0 = __TSC;
        siluMulVec(F_Y, F_Y + FF, F_ACT, FF);
        sa = quantVec(F_ACT, FF, A); gPh[5] += __TSC - t0;
        if (l == 0) { dbgDump(7, F_ACT, 16); }
        engLinear(1, A, sa, dnT, FF, D, gNbD, F_Y);
        for (i = 0; i < D; i++) F_X[i] += F_Y[i];
        if (l == 0) { dbgDump(8, F_Y, 16); dbgDump(9, F_X, 16); }
        if (l == 1) dbgDump(10, F_X, 16);
        if (l == gNL - 1u) dbgDump(11, F_X, 16);
    }
    if (wantLogits) engHead(outTok, outScore);
}

/* P_X and y share 0x20000 bytes, checked before selecting a batch.
 * During attention P_A holds at most 0x4000 bytes, ending at F_P. The FF
 * projection can reuse F_P, ending at 0x45000 before L2_PAR.
 * Gate/up output follows the two D-wide tiles (end <= 0xd8500). Flush it
 * before the arena is returned to DMA for down projection and attention. */
#define P_X   ((float *)(L2B + 0x0D000))
#define P_A   ((int8_t *)(L2B + 0x2D000))
#define P_GU  ((float *)(L2B + 0xE0000))  /* up to 0x100000 bytes before L2_CTX */

/* A larger batch is legal only if every phase fits. Check both activation
 * lifetimes because FF can reuse the attention scratch after attention. */
static int prefillFits(uint32_t rows)
{
    return rows * (gD + gQKV) * sizeof(float) <= 0x20000u &&
           rows * gD <= 0x4000u && rows * gFF <= 0x24000u &&
           2u * rows * gFF * sizeof(float) <= 0x100000u;
}

/* Two adjacent queries share a KV prefix. Preserve the original reduction
 * order for each 64-wide head. Only the second query sees the last key.
 * The projection output overwrites the consumed Q vectors in place. */
static inline float dot64(const float *q, const float *k)
{
    __float8 a = (__float8)(0.f), b = (__float8)(0.f);
    uint32_t i;
    for (i = 0; i < 64u; i += 16u) {
        a += *(const __float8 *)(q + i) * *(const __float8 *)(k + i);
        b += *(const __float8 *)(q + i + 8) * *(const __float8 *)(k + i + 8);
    }
    return hsum8(a + b) * gAttScale;
}

static void attentionPair(float *q0, float *q1, const float *keys, const float *values, uint32_t T)
{
    float *p0 = F_P, *p1 = F_P + gTmax;
    uint32_t t, i;
    for (t = 0; t < T; t++) {
        const float *k = keys + t * gKVD;
        p0[t] = dot64(q0, k);
        p1[t] = dot64(q1, k);
    }
    p1[T] = dot64(q1, keys + T * gKVD);
    causalSoftmax(p0, T);
    causalSoftmax(p1, T + 1u);
    for (i = 0; i < 64u; i += 32u) {
        __float8 a0 = (__float8)(0.f), a1 = a0, a2 = a0, a3 = a0;
        __float8 b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        const __float8 *v;
        __float8 w;
        for (t = 0; t < T; t++) {
            __float8 u = (__float8)(p0[t]);
            w = (__float8)(p1[t]);
            v = (const __float8 *)(values + t * gKVD + i);
            a0 += u * v[0]; a1 += u * v[1]; a2 += u * v[2]; a3 += u * v[3];
            b0 += w * v[0]; b1 += w * v[1]; b2 += w * v[2]; b3 += w * v[3];
        }
        v = (const __float8 *)(values + T * gKVD + i);
        w = (__float8)(p1[T]);
        b0 += w * v[0]; b1 += w * v[1]; b2 += w * v[2]; b3 += w * v[3];
        *(__float8 *)(q0+i) = a0; *(__float8 *)(q0+i+8) = a1;
        *(__float8 *)(q0+i+16) = a2; *(__float8 *)(q0+i+24) = a3;
        *(__float8 *)(q1+i) = b0; *(__float8 *)(q1+i+8) = b1;
        *(__float8 *)(q1+i+16) = b2; *(__float8 *)(q1+i+24) = b3;
    }
}

/* Called after all new K/V rows have been written back to DDR. */
static int attentionBlock(float *y, uint32_t layer, uint32_t pos, uint32_t rows)
{
    const uint8_t *k = KVBASE + (size_t)layer * 2u * gTmax * gKvRow;
    const uint8_t *v = k + (size_t)gTmax * gKvRow;
    uint32_t r, h, group = gNH / gNKV;
    uint64_t start = __TSC;
    if (engDmaStart(k, L2_KT, gKvRow, pos + rows) || engDmaWait() ||
        engDmaStart(v, L2_VT, gKvRow, pos + rows) || engDmaWait()) return -1;
    gPh[6] += __TSC - start;
    start = __TSC;
    for (h = 0; h < gNH; h++) {
        uint32_t off = (h / group) * 64u;
        for (r = 0; r < rows; r += 2u) {
            float *q = y + r * gQKV + h * 64u;
            attentionPair(q, q + gQKV, (const float *)L2_KT + off,
                          (const float *)L2_VT + off, pos + r + 1u);
        }
    }
    gPh[1] += __TSC - start;
    return 0;
}

static int prefillRows(const uint32_t *ids, uint32_t pos, uint32_t rows, int shared, int last, uint32_t *outTok, float *score)
{
    int shape = rows == 16u ? 6 : (rows == 8u ? 4 : 2);
    float *y = P_X + rows * gD;
    const uint32_t D = gD, FF = gFF, Q = gQKV, half = gHD / 2u;
    const size_t tile = (size_t)(D + 5u) * 128u;
    uint32_t l, r, i;
    float sa[16], cs[16][64], sn[16][64];
    for (r = 0; r < rows; r++) {
        const uint8_t *tb = BLOB + gEmbOff + (ids[r] / 128u) * tile;
        uint32_t col = ids[r] % 128u;
        float b = ((const float *)(tb + D * 128u))[col];
        for (i = 0; i < D; i++) P_X[r * D + i] = (float)(int8_t)tb[i * 128u + col] * b;
        for (i = 0; i < half; i++) {
            float a = (float)(pos + r) * gInvFreq[i];
            cs[r][i] = cosf(a); sn[r][i] = sinf(a);
        }
    }
    for (l = 0; l < gNL; l++) {
        const uint8_t *qkv = BLOB + gLayerOff[l], *o = qkv + (Q / 128u) * tile;
        const uint8_t *gu = o + (D / 128u) * tile, *dn = gu + (2u * FF / 128u) * tile;
        const float *bias = (const float *)L2_PAR, *n1 = bias + Q, *n2 = n1 + D;
        engCopy(dn + (size_t)D * (FF + 5u), L2_PAR, (Q + 2u * D) * 4u);
        for (r = 0; r < rows; r++) {
            rmsnorm(P_X + r * D, n1, F_H, D);
            sa[r] = quantVec(F_H, D, P_A + r * D);
        }
        CacheP_wb(P_A, rows * D, CacheP_TYPE_L1D);
        if (engLinearRows(shape, P_A, sa, qkv, D, Q, 128u, y)) return -1;
        if (shared) {
            for (r = 0; r < rows; r++) appendKV(y + r * Q, l, pos + r, bias, cs[r], sn[r]);
            if (attentionBlock(y, l, pos, rows)) return -1;
            for (r = 0; r < rows; r++) sa[r] = quantVec(y + r * Q, D, P_A + r * D);
        } else {
            for (r = 0; r < rows; r++) {
                memcpy(F_QKV, y + r * Q, Q * sizeof(float));
                appendAndAttend(l, pos + r, bias, cs[r], sn[r]);
                sa[r] = quantVec(F_ATT, D, P_A + r * D);
            }
        }
        CacheP_wb(P_A, rows * D, CacheP_TYPE_L1D);
        if (engLinearRows(shape, P_A, sa, o, D, D, 128u, y)) return -1;
        for (i = 0; i < rows * D; i++) P_X[i] += y[i];
        for (r = 0; r < rows; r++) {
            rmsnorm(P_X + r * D, n2, F_H, D);
            sa[r] = quantVec(F_H, D, P_A + r * D);
        }
        CacheP_wb(P_A, rows * D, CacheP_TYPE_L1D);
        if (engLinearRows(shape, P_A, sa, gu, D, 2u * FF, 128u, P_GU)) {
            CacheP_wbInv(P_GU, 2u * rows * FF * sizeof(float), CacheP_TYPE_L1D);
            return -1;
        }
        for (r = 0; r < rows; r++) {
            float *gate = P_GU + r * 2u * FF;
            siluMulVec(gate, gate + FF, gate, FF);
            sa[r] = quantVec(gate, FF, P_A + r * FF);
        }
        CacheP_wbInv(P_GU, 2u * rows * FF * sizeof(float), CacheP_TYPE_L1D);
        CacheP_wb(P_A, rows * FF, CacheP_TYPE_L1D);
        if (engLinearRows(shape + 1, P_A, sa, dn, FF, D, gNbD, y)) return -1;
        for (i = 0; i < rows * D; i++) P_X[i] += y[i];
    }
    if (last) {
        memcpy(F_X, P_X + (rows - 1u) * D, D * sizeof(float));
        engHead(outTok, score);
    }
    return 0;
}

/* ---------- blob header (decoder, magic 'LLM1') ----------
 * v2: u32 [0] magic [1] 2 [2] layers [3] hidden [4] intermediate [5] vocab [6] heads [7] kv heads [8] head dim
 *         [9] columns per down_proj tile [10] rope theta (f32) [11] rms eps (f32)
 *     u64 @64: embed offset, final-norm offset, end    u64 @256: layer offsets
 * v1: Qwen2.5-0.5B only (24 layers, offsets @32, embed/final-norm/end @224/@240/@256) */
static int engParseHeader(void)
{
    const volatile uint32_t *hd = (const volatile uint32_t *)BLOB; uint32_t i, err = 0;
    if (hd[0] != 0x4C4C4D31u) return 0;
    if (hd[1] == 1u) {
        const volatile uint64_t *q = (const volatile uint64_t *)(BLOB + 32);
        gNL = hd[2]; gD = hd[3]; gFF = hd[4]; gV = hd[5]; gNH = 14u; gNKV = 2u; gHD = 64u; gNbD = 64u; gTheta = 1000000.0f; gEps = 1e-6f;
        if (gNL != 24u || gD != 896u) err = 1;
        else { for (i = 0; i < 24u; i++) gLayerOff[i] = q[i]; gEmbOff = q[24]; gFnOff = q[26]; gEnd = q[28]; }
    } else if (hd[1] == 2u) {
        const volatile uint64_t *q = (const volatile uint64_t *)(BLOB + 64), *lo = (const volatile uint64_t *)(BLOB + 256);
        union { uint32_t u; float f; } th, ep; th.u = hd[10]; ep.u = hd[11];
        gNL = hd[2]; gD = hd[3]; gFF = hd[4]; gV = hd[5]; gNH = hd[6]; gNKV = hd[7]; gHD = hd[8]; gNbD = hd[9]; gTheta = th.f; gEps = ep.f;
        gEmbOff = q[0]; gFnOff = q[1]; gEnd = q[2];
        if (gNL == 0u || gNL > MAX_L) err = 2; else for (i = 0; i < gNL; i++) gLayerOff[i] = lo[i];
    } else err = 9;
    gKVD = gNKV * gHD; gQKV = gD + 2u * gKVD; gKvRow = gKVD * 4u;
    if (!err && (gD == 0u || gD > MAX_D || gD % 128u || gNH == 0u || gNKV == 0u || gNH % gNKV || gNH * gHD != gD || gHD > 128u || gHD % 64u ||
                 gQKV > MAX_QKV || gQKV % 128u || gFF == 0u || gFF > MAX_FF || (2u * gFF) % 128u || gV == 0u || gV % 128u ||
                 (gNbD != 32u && gNbD != 64u && gNbD != 128u) || gD % gNbD || gKvRow % 128u || !(gTheta > 1.0f) || !(gEps > 0.0f))) err = 3;
    if (!err && (2u * (gD + 5u) * 128u > L2_BUFSZ || 2u * (gFF + 5u) * gNbD > L2_BUFSZ)) err = 4;
    if (!err && (gEnd > WIN_SIZE || gEmbOff >= gEnd || gFnOff >= gEnd)) err = 5;
    for (i = 0; !err && i < gNL; i++) if (gLayerOff[i] < 0x100000ull || gLayerOff[i] >= gEmbOff) err = 6;   /* layers lie between the header and the embedding */
    if (err) {
        if (!gHdrBad) Ipc_Trace_printf("eng: unsupported model in the weight window (header v%u, error %u)\n", (unsigned)hd[1], (unsigned)err);
        gHdrBad = 1; return 0;
    }
    gTmax = TMAX_MAX;
    while (gTmax > 64u && ((uint64_t)gNL * 2u * gTmax * gKvRow > KV_BYTES || gNH * gTmax > F_P_FLOATS)) gTmax >>= 1;
    gKvCh = KV_CHUNK_BYTES / gKvRow; if (gKvCh > gTmax) gKvCh = gTmax;
    gAttScale = 1.0f / sqrtf((float)gHD);
    for (i = 0; i < gHD / 2u; i++) gInvFreq[i] = powf(gTheta, -(float)(2u * i) / (float)gHD);
    memset(gHndOk, 0, sizeof(gHndOk));
    Ipc_Trace_printf("eng: weights found: %u layers, hidden %u, ffn %u, heads %u/%u x %u, vocab %u, context %u, %u MB\n",
        (unsigned)gNL, (unsigned)gD, (unsigned)gFF, (unsigned)gNH, (unsigned)gNKV, (unsigned)gHD, (unsigned)gV, (unsigned)gTmax, (unsigned)(gEnd >> 20));
    return 1;
}

/* ---------- mailbox protocol (uint32 words) ----------
 * [0] req_seq (A53)  [1] ack_seq (C7x)  [2] n_prompt  [3] n_gen  [4] status (0 idle,1 busy,2 done,3 error)
 * [5] out_n  [6] prefill kcycles  [7] decode kcycles  [8] eos id  [9] alive counter  [10] last token score*1000
 * [16..16+1024) prompt ids   [1100..1100+512) generated ids */
/* ---------- RPMsg remote service "llm.engine" ----------
 * cmd 0 reset session | cmd 1 feed tokens: prm = {u32 n; u32 ids[n]} | cmd 2 generate: prm = {u32 n_gen; u32 eos} -> reply prm = {u32 n_out; u32 ids[n_out]; ... u32 [P-2]=cycles/1000}
 * The client must send full-size messages (prm_size = RPC_PRM) because the reply reuses the request buffer length. */
#define RPC_PRM 416u
static volatile uint32_t gRpcPend, gRpcDone; static uint32_t gRpcCmd; static uint32_t gRpcBuf[RPC_PRM / 4];
static uint32_t gPos, gLast;
static int32_t llmRpcHandler(char *name, uint32_t cmd, void *prm, uint32_t prm_size, uint32_t flags)
{
    uint32_t t = 0; (void)name; (void)flags;
    if (prm_size < RPC_PRM) return -2;
    memcpy(gRpcBuf, prm, RPC_PRM); gRpcCmd = cmd; gRpcDone = 0; gRpcPend = 1;
    while (!gRpcDone) { appLogWaitMsecs(1u); if (++t > 600000u) return -3; }
    memcpy(prm, gRpcBuf, RPC_PRM); return 0;
}
static void rpcService(void)
{
    uint32_t i, n; float sc = 0.f; uint64_t t0 = __TSC;
    switch (gRpcCmd) {
    case 0: gPos = 0; gRpcBuf[0] = 0; break;
    case 14: /* up to sixteen rows with shared causal attention */
    case 13: /* sixteen rows when all workspaces fit */
    case 12: /* eight rows when space permits, then four, then serial */
    case 11: /* four rows, same wire format as command 1 */
    case 1: {
        uint32_t sharedRows = 0;
        n = gRpcBuf[0]; if (n > 103u || gPos + n >= gTmax) { gRpcBuf[0] = 0xFFFFFFFFu; break; }
        i = 0;
        if (gRpcCmd != 1u) {
            uint32_t rows;
            int use16 = gRpcCmd >= 13u && prefillFits(16u);
            int use8 = gRpcCmd >= 12u && prefillFits(8u);
            if (gEncMode) { gRpcBuf[0] = 0xFFFFFFFFu; break; }
            for (i = 0; i < n; i++) if (gRpcBuf[1 + i] >= gV) break;
            if (i != n) { gRpcBuf[0] = 0xFFFFFFFFu; break; }
            for (i = 0; i + 4u <= n; i += rows) {
                int shared;
                rows = use16 && n - i >= 16u ? 16u : (use8 && n - i >= 8u ? 8u : 4u);
                shared = gRpcCmd == 14u && gHD == 64u && gPos + rows <= gKvCh;
                if (prefillRows(gRpcBuf + 1 + i, gPos, rows, shared, i + rows == n, &gLast, &sc)) {
                    gPos -= i; gRpcBuf[0] = 0xFFFFFFFDu; break;
                }
                if (shared) sharedRows += rows;
                gPos += rows;
            }
            if (gRpcBuf[0] != n) break;
        }
        for (; i < n; i++) { uint32_t id = gRpcBuf[1 + i]; engForward(id, gPos, i == n - 1u, &gLast, &sc); gPos++; }
        /* Report completed 16-row groups in the reply after consuming all IDs. */
        if (gRpcCmd == 13u) gRpcBuf[1] = prefillFits(16u) ? n / 16u : 0u;
        if (gRpcCmd == 14u) gRpcBuf[1] = sharedRows;
        gRpcBuf[0] = n; break; }
    case 2: {
        uint32_t ng = gRpcBuf[0], eos = gRpcBuf[1], out = 0;
        if (ng > 100u) ng = 100u;
        while (out < ng && gPos < gTmax - 1u) {
            uint32_t cur = gLast; gRpcBuf[1 + out] = cur; out++;
            if (cur == eos) break;
            engForward(cur, gPos, 1, &gLast, &sc); gPos++;
        }
        gRpcBuf[0] = out; break; }
    case 10: {  /* DMA bandwidth test, DDR (weight window) -> L2, one transfer in flight:
                 * prm[0]=row bytes prm[1]=rows per transfer prm[2]=window offset (MB) prm[3]=MB per pass prm[4]=passes
                 * reply prm[0..1]=cycles (lo, hi) prm[2]=transfers prm[3]=MB/s */
        uint32_t rb = gRpcBuf[0], rows = gRpcBuf[1], off = gRpcBuf[2], mbs = gRpcBuf[3], passes = gRpcBuf[4], chunk = rb * rows, nch, p, k, cnt = 0, bad = 0;
        uint64_t tb, bytes;
        if (rb == 0u || rows == 0u || rb > 65535u || rows > 65535u || chunk > 0x100000u || mbs == 0u || off + mbs > (uint32_t)(WIN_SIZE >> 20) || passes == 0u || passes > 1000u) { gRpcBuf[0] = 0xFFFFFFFFu; break; }
        nch = (mbs << 20) / chunk; tb = __TSC;
        for (p = 0; p < passes && !bad; p++)
            for (k = 0; k < nch && !bad; k++) {
                if (engDma2D(BLOB + ((uint64_t)off << 20) + (uint64_t)k * chunk, rb, L2_BUF0, rb, rb, rows, 0u, 0u) != 0 || engDmaWait() != 0) bad = 1;
                else cnt++;
            }
        tb = __TSC - tb; bytes = (uint64_t)cnt * chunk;
        gRpcBuf[0] = (uint32_t)tb; gRpcBuf[1] = (uint32_t)(tb >> 32); gRpcBuf[2] = cnt;
        gRpcBuf[3] = tb ? (uint32_t)(bytes * (gClk / 1000000u) / tb) : 0u;
        if (bad) gRpcBuf[0] = 0xFFFFFFFDu;
        Ipc_Trace_printf("eng(" CORE_TAG "): dma bench %ux%u B, %u transfers, %u MB/s\n", (unsigned)rb, (unsigned)rows, (unsigned)cnt, (unsigned)gRpcBuf[3]);
        break; }
    case 9: gHdrOk = 0; gHdrBad = 0; gEncMode = 0; gPos = 0; gRpcBuf[0] = 0; break;     /* rescan the weight window (after loading another model) */
    case 3: {   /* embed: prm[0] = N tokens (X already in the window); reply prm[0] = status */
        int rc; uint64_t te = __TSC;
        rc = gEncMode ? encEmbed(gRpcBuf[0]) : -99;
        Ipc_Trace_printf("enc: embed N=%u rc=%d %u Mcyc: linear %u (gemm %u dequant %u dma-wait %u) attn %u (dma %u transpose %u scores %u softmax %u pv %u) norm/quant %u act-quant %u rope %u\n",
            (unsigned)gRpcBuf[0], rc, (unsigned)((__TSC - te) / 1000000u), (unsigned)(gPh[0] / 1000000u), (unsigned)(gPh[6] / 1000000u), (unsigned)(gPh[7] / 1000000u), (unsigned)(gPh[2] / 1000000u),
            (unsigned)(gPh[1] / 1000000u), (unsigned)(gAt[0] / 1000000u), (unsigned)(gAt[1] / 1000000u), (unsigned)(gAt[2] / 1000000u), (unsigned)(gAt[3] / 1000000u), (unsigned)(gAt[4] / 1000000u), (unsigned)(gPh[3] / 1000000u), (unsigned)(gPh[5] / 1000000u), (unsigned)(gPh[4] / 1000000u));
        memset(gAt, 0, sizeof(gAt));
        gRpcBuf[0] = (uint32_t)rc; break; }
    default: gRpcBuf[0] = 0xFFFFFFFEu; break;
    }
    gRpcBuf[RPC_PRM / 4 - 1u] = (uint32_t)((__TSC - t0) / 1000u);
    gRpcBuf[RPC_PRM / 4 - 2u] = gPos;
    gRpcDone = 1; gRpcPend = 0;
}


/* ===================================================================================================
 * ENCODER path (blob magic 'ENC1'): bidirectional Llama-style embedding model (Bilge-embedding-1B), 32-row weight passes.
 * Window layout: header 0..0x80000 | mailbox 0x80000.. | output f32[2048] @0x90000 | rope [pos][cos32|sin32] @0xA0000
 *                X f32[N][2048] @0x100000 | Q @0x300000 | K @0x500000 | V @0x580000 | ATT @0x600000 | layers..
 * tile = [K rows int8 x nblk][4 rows f32 b][1 row shift], padded to 1 KB.
 * =================================================================================================== */
#define E_L 16u
#define E_D 2048u
#define E_FF 8192u
#define E_H 32u
#define E_KVH 8u
#define E_HD 64u
#define E_M 32u                 /* rows per weight pass (MMALIB M) */
#define E_NMAX 128u
#define E_T1 263168u            /* tile bytes: K=2048,n=128 and K=8192,n=32 both pad to 257 KB */
/* L2 map (CTX/TR from 0x1E0000): the big region is reused phase by phase:
 *   QKV phase: XB | normed rows | QKV out      O-proj/norm2: XB | ATT/normed rows      gate/up: ACT (1 MB)      down: XB
 *   attention: KT | VT | QT | S | OT | K^T */
#define E_SA   ((float *)(L2B + 0x0))
#define E_A8   ((int8_t *)(L2B + 0x1000))       /* 32 x 8192 */
#define E_O8   ((int8_t *)(L2B + 0x41000))      /* 32 x 128 */
#define E_TB0  (L2B + 0x42000)
#define E_TB1  (L2B + 0x82400)
#define E_TG   ((float *)(L2B + 0xC3000))       /* 32 x 128 */
#define E_TU   ((float *)(L2B + 0xC7000))
#define E_PAR  ((float *)(L2B + 0xCB000))       /* norm weights g1 | g2 */
#define E_FS   ((float *)(L2B + 0xCF000))
#define E_ROPE_L2 ((float *)(L2B + 0xD1000))    /* [pos][cos32|sin32], 128 positions */
#define E_BIG  (L2B + 0xD9000)                  /* 0x107000 bytes up to 0x1E0000 */
#define E_XB   ((float *)(E_BIG))               /* 32 x 2048 residual rows */
#define E_ACT  ((float *)(E_BIG))               /* 32 x 8192 SiLU(gate)*up (XB is parked in DDR meanwhile) */
#define E_TMP  ((float *)(E_BIG + 0x40000))     /* 32 x 2048: attention output rows / normed rows */
#define E_QKV  ((float *)(E_BIG + 0x80000))     /* 32 x 3072 */
#define E_KT   ((float *)(E_BIG + 0x00000))
#define E_VT   ((float *)(E_BIG + 0x08000))
#define E_QT   ((float *)(E_BIG + 0x10000))
#define E_S    ((float *)(E_BIG + 0x18000))     /* 128 x 128 */
#define E_OT   ((float *)(E_BIG + 0x28000))
#define E_KTT  ((float *)(E_BIG + 0x30000))     /* K transposed [d][NP] */
static uint8_t gEH[2][2][16][8192] __attribute__((aligned(128))); static uint8_t gEHok[2][2][16]; static uint8_t *gEHp[2][2][16];
/* the handles MMALIB reads on every call live in L2 (after the DMA context / TR memory) while they fit, else in DDR */
#define E_HPOOL     (L2B + 0x1F1000)
#define E_HPOOL_SZ  0xF000u
static uint32_t gEHused;
static uint64_t gELayerOff[16], gEFnOff;

/* GEMM handle: kind 0 = K 2048 x 128 cols, 1 = K 8192 x 32 cols; M = 32 rows, or 16 when the block has at most 16 rows */
static uint8_t *encHandle(int kind, uint32_t sh, uint32_t rows)
{
    uint32_t K = kind ? 8192u : 2048u, N = kind ? 32u : 128u, big = rows > 16u, M = big ? 32u : 16u;
    if (sh > 15u) sh = 15u;
    if (!gEHok[big][kind][sh]) {
        MMALIB_bufParams3D_t a = { MMALIB_INT8, K, M, (int32_t)K, 1, (int32_t)(K * M) };
        MMALIB_bufParams3D_t b = { MMALIB_INT8, N, K, (int32_t)N, 1, (int32_t)(K * N) };
        MMALIB_bufParams3D_t c = { MMALIB_INT8, N, M, (int32_t)N, 1, (int32_t)(N * M) };
        MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_InitArgs ia; MMALIB_STATUS st;
        memset(&ia, 0, sizeof(ia));
        ia.funcStyle = MMALIB_FUNCTION_OPTIMIZED; ia.shift = (int32_t)sh; ia.activationType = MMALIB_SATURATION; ia.pSatMax = 127; ia.pSatMin = -128;
        ia.bTranspose = MMALIB_LINALG_MATRIXMATRIXMULTIPLY_IXX_IXX_OXX_B_NON_TRANSPOSED;
        {   uint32_t hs = (uint32_t)MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_getHandleSize(&ia), hr = (hs + 127u) & ~127u;
            if (hs > sizeof(gEH[0][0][0])) { Ipc_Trace_printf("enc: gemm handle too large\n"); return NULL; }
            if (gEHused + hr <= E_HPOOL_SZ) { gEHp[big][kind][sh] = E_HPOOL + gEHused; gEHused += hr; } else gEHp[big][kind][sh] = gEH[big][kind][sh];
            if (gEHp[big][kind][sh] == gEH[big][kind][sh]) Ipc_Trace_printf("enc: gemm handle kind %d M %u shift %u in DDR (L2 pool full)\n", kind, (unsigned)M, (unsigned)sh);
        }
        st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init_checkParams(gEHp[big][kind][sh], &a, &b, &c, &ia);
        if (st == MMALIB_SUCCESS) st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init(gEHp[big][kind][sh], &a, &b, &c, &ia);
        if (st != MMALIB_SUCCESS) { Ipc_Trace_printf("enc: gemm init kind %d M %u shift %u status %d\n", kind, (unsigned)M, (unsigned)sh, (int)st); return NULL; }
        gEHok[big][kind][sh] = 1;
    }
    return gEHp[big][kind][sh];
}
static inline __float8 vexp8(__float8 z)
{
    const __float8 vlog2e = (__float8)(1.4426950409f), vmagic = (__float8)(12582912.0f), vone = (__float8)(1.0f);
    const __float8 c1 = (__float8)(0.6931472f), c2 = (__float8)(0.2402265f), c3 = (__float8)(0.0555041f), c4 = (__float8)(0.0096181f), c5 = (__float8)(0.0013333f);
    __float8 t, r, f, e; __int8 ni;
    z = __max(z, (__float8)(-80.0f)); z = __min(z, (__float8)(80.0f));
    t = z * vlog2e; r = (t + vmagic) - vmagic; f = t - r; ni = __float_to_int(r);
    e = vone + f * (c1 + f * (c2 + f * (c3 + f * (c4 + f * c5))));
    return __as_float8((__as_int8(e)) + (ni << 23));
}
static void rmsnormN(const float *x, const float *w, float *out, uint32_t n, float eps)
{
    uint32_t i; float ss, inv; __float8 acc = (__float8)(0.0f), vi;
    for (i = 0; i < n; i += 8) { __float8 v = *(const __float8 *)(x + i); acc += v * v; }
    ss = hsum8(acc); inv = 1.0f / sqrtf(ss / (float)n + eps); vi = (__float8)(inv);
    for (i = 0; i < n; i += 8) *(__float8 *)(out + i) = *(const __float8 *)(x + i) * vi * *(const __float8 *)(w + i);
}
/* dst[c] (=|+=) o8[c] * sc * b[c], c < n (multiple of 8), 8 at a time */
/* mode 0: dst[m*ldd + j*nblk + c] = value;  mode 1 (gate/up interleaved tiles): dst = silu(g)*u ;  mode 2: dst += value (residual) */
static int encLinear(int kind, const int8_t *A, const float *sa, uint32_t rows, const uint8_t *W, uint32_t K, uint32_t Ntot, uint32_t nblk, int mode, float *dst, uint32_t ldd)
{
    uint32_t nb = Ntot / nblk, tb = E_T1, j, m; uint8_t *buf[2]; uint64_t t0 = __TSC; uint32_t tailOff = K * nblk;
    buf[0] = E_TB0; buf[1] = E_TB1;
    if (engDma2D(W, 1024u, buf[0], 1024u, 1024u, tb / 1024u, tailOff, tb - tailOff)) return -1;
    for (j = 0; j < nb; j++) {
        uint8_t *t, *h; uint32_t sh; float sc[E_M]; const float *b; float *dd; uint64_t tw = __TSC;
        if (engDmaWait()) return -2;
        gPh[2] += __TSC - tw;
        if (j + 1 < nb && engDma2D(W + (size_t)(j + 1) * tb, 1024u, buf[(j + 1) & 1], 1024u, 1024u, tb / 1024u, tailOff, tb - tailOff)) return -3;
        t = buf[j & 1]; sh = t[(size_t)(K + 4u) * nblk]; b = (const float *)(t + (size_t)K * nblk);
        h = encHandle(kind, sh, rows); if (!h) return -4;
        tw = __TSC; MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_exec(h, A, t, E_O8); gPh[6] += __TSC - tw; tw = __TSC;
        for (m = 0; m < rows; m++) sc[m] = sa[m] * (float)(1u << (sh > 15u ? 15u : sh));
        if (mode == 1) {
            float *tg = (j & 1u) ? E_TU : E_TG;
            for (m = 0; m < rows; m++) deqRow(E_O8 + m * nblk, b, sc[m], tg + m * nblk, nblk, 0);
            if (j & 1u) for (m = 0; m < rows; m++) siluMulVec(E_TG + m * nblk, E_TU + m * nblk, dst + m * ldd + (j >> 1) * nblk, nblk);
        } else if (mode == 2) {
            for (m = 0; m < rows; m++) { dd = dst + m * ldd + j * nblk; deqRow(E_O8 + m * nblk, b, sc[m], dd, nblk, 1); }
        } else {
            for (m = 0; m < rows; m++) { dd = dst + m * ldd + j * nblk; deqRow(E_O8 + m * nblk, b, sc[m], dd, nblk, 0); }
        }
        gPh[7] += __TSC - tw;
    }
    gPh[0] += __TSC - t0; return 0;
}
static void encQuantRows(const float *x, uint32_t rows, uint32_t K)   /* -> E_A8 / E_SA, zero-pads to E_M rows */
{
    uint32_t m;
    for (m = 0; m < rows; m++) E_SA[m] = quantVec(x + (size_t)m * K, K, E_A8 + (size_t)m * K);
    for (; m < E_M; m++) { memset(E_A8 + (size_t)m * K, 0, K); E_SA[m] = 1.0f; }
    CacheP_wb(E_A8, E_M * K, CacheP_TYPE_L1D);
}
static inline float hmax8(__float8 v) { float t[8] __attribute__((aligned(32))); uint32_t i; float m; *(__float8 *)t = v; m = t[0]; for (i = 1; i < 8; i++) if (t[i] > m) m = t[i]; return m; }
/* bidirectional attention, one kv group (4 query heads) at a time; K is transposed so that the scores are computed 4 queries x 32 keys per step */
static void encAttention(uint32_t N, uint8_t *io)
{
    uint32_t g, q4, t, s, d, NP = (N + 31u) & ~31u, NQ = (N + 3u) & ~3u; uint64_t t0 = __TSC, tA = t0, t1 = t0;
    for (g = 0; g < E_KVH; g++) {
        engDma2D(io + 0x500000 + g * 256u, 2048u, (uint8_t *)E_KT, 256u, 256u, N, 0, N * 256u); engDmaWait();
        engDma2D(io + 0x580000 + g * 256u, 2048u, (uint8_t *)E_VT, 256u, 256u, N, 0, N * 256u); engDmaWait();
        gAt[0] += __TSC - t0; t1 = __TSC;
        for (d = 0; d < E_HD; d++) {
            float *row = E_KTT + d * NP;
            for (s = 0; s < N; s++) row[s] = E_KT[s * E_HD + d];
            for (; s < NP; s++) row[s] = 0.0f;
        }
        for (q4 = 0; q4 < E_H / E_KVH; q4++) {
            uint32_t hh = g * (E_H / E_KVH) + q4;
            gAt[1] += __TSC - t1; t1 = __TSC;
            engDma2D(io + 0x300000 + hh * 256u, 8192u, (uint8_t *)E_QT, 256u, 256u, N, 0, N * 256u); engDmaWait();
            gAt[0] += __TSC - t1; t1 = __TSC;
            for (t = N; t < NQ; t++) for (d = 0; d < E_HD; d += 8) *(__float8 *)(E_QT + t * E_HD + d) = (__float8)(0.0f);
            /* scores S[t][s] = q_t . k_s / 8: 32 keys (a hot 8 KB slice of K^T) x 4 queries per step */
            for (s = 0; s < NP; s += 32) {
                const float *kb = E_KTT + s;
                for (t = 0; t < NQ; t += 4) {
                    const float *qa = E_QT + t * E_HD, *qb = qa + E_HD, *qc = qb + E_HD, *qd = qc + E_HD;
                    __float8 a00 = (__float8)(0.0f), a01 = a00, a02 = a00, a03 = a00, a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                    __float8 a20 = a00, a21 = a00, a22 = a00, a23 = a00, a30 = a00, a31 = a00, a32 = a00, a33 = a00;
                    _Pragma("MUST_ITERATE(64,64,64)") _Pragma("UNROLL(1)")
                    for (d = 0; d < E_HD; d++) {
                        const float *k = kb + d * NP;
                        __float8 k0 = *(const __float8 *)(k), k1 = *(const __float8 *)(k + 8), k2 = *(const __float8 *)(k + 16), k3 = *(const __float8 *)(k + 24);
                        __float8 xa = (__float8)(qa[d]), xb = (__float8)(qb[d]), xc = (__float8)(qc[d]), xd = (__float8)(qd[d]);
                        a00 += xa * k0; a01 += xa * k1; a02 += xa * k2; a03 += xa * k3;
                        a10 += xb * k0; a11 += xb * k1; a12 += xb * k2; a13 += xb * k3;
                        a20 += xc * k0; a21 += xc * k1; a22 += xc * k2; a23 += xc * k3;
                        a30 += xd * k0; a31 += xd * k1; a32 += xd * k2; a33 += xd * k3;
                    }
                    {   const __float8 sc = (__float8)(0.125f); float *o = E_S + t * 128u + s;
                        *(__float8 *)(o) = a00 * sc; *(__float8 *)(o + 8) = a01 * sc; *(__float8 *)(o + 16) = a02 * sc; *(__float8 *)(o + 24) = a03 * sc; o += 128;
                        *(__float8 *)(o) = a10 * sc; *(__float8 *)(o + 8) = a11 * sc; *(__float8 *)(o + 16) = a12 * sc; *(__float8 *)(o + 24) = a13 * sc; o += 128;
                        *(__float8 *)(o) = a20 * sc; *(__float8 *)(o + 8) = a21 * sc; *(__float8 *)(o + 16) = a22 * sc; *(__float8 *)(o + 24) = a23 * sc; o += 128;
                        *(__float8 *)(o) = a30 * sc; *(__float8 *)(o + 8) = a31 * sc; *(__float8 *)(o + 16) = a32 * sc; *(__float8 *)(o + 24) = a33 * sc; }
                }
            }
            gAt[2] += __TSC - t1; t1 = __TSC;
            /* softmax over s < N (padded keys masked) */
            for (t = 0; t < N; t++) {
                float *S = E_S + t * 128u; __float8 vm = (__float8)(-1e30f), vs = (__float8)(0.0f), vinv;
                for (s = N; s < NP; s++) S[s] = -1e30f;
                for (s = 0; s < NP; s += 8) vm = __max(vm, *(const __float8 *)(S + s));
                vm = (__float8)(hmax8(vm));
                for (s = 0; s < NP; s += 8) { __float8 e = vexp8(*(const __float8 *)(S + s) - vm); *(__float8 *)(S + s) = e; vs += e; }
                vinv = (__float8)(1.0f / hsum8(vs));
                for (s = 0; s < NP; s += 8) *(__float8 *)(S + s) = *(const __float8 *)(S + s) * vinv;
            }
            gAt[3] += __TSC - t1; t1 = __TSC;
            /* out_t = sum_s p[t][s] v_s, two queries at a time */
            for (t = 0; t < N; t += 2) {
                const float *restrict pa = E_S + t * 128u, *restrict pb = pa + 128u; uint32_t two = (t + 1u < N);   /* S row N (odd N) is finite padding */
                __float8 x0 = (__float8)(0.0f), x1 = x0, x2 = x0, x3 = x0, x4 = x0, x5 = x0, x6 = x0, x7 = x0;
                __float8 y0 = x0, y1 = x0, y2 = x0, y3 = x0, y4 = x0, y5 = x0, y6 = x0, y7 = x0;
                _Pragma("MUST_ITERATE(1,128,1)") _Pragma("UNROLL(1)")
                for (s = 0; s < N; s++) {
                    const float *v = E_VT + s * E_HD; __float8 p = (__float8)(pa[s]), r = (__float8)(pb[s]), w;
                    w = *(const __float8 *)(v +  0); x0 += p * w; y0 += r * w;
                    w = *(const __float8 *)(v +  8); x1 += p * w; y1 += r * w;
                    w = *(const __float8 *)(v + 16); x2 += p * w; y2 += r * w;
                    w = *(const __float8 *)(v + 24); x3 += p * w; y3 += r * w;
                    w = *(const __float8 *)(v + 32); x4 += p * w; y4 += r * w;
                    w = *(const __float8 *)(v + 40); x5 += p * w; y5 += r * w;
                    w = *(const __float8 *)(v + 48); x6 += p * w; y6 += r * w;
                    w = *(const __float8 *)(v + 56); x7 += p * w; y7 += r * w;
                }
                {   float *o = E_OT + t * E_HD;
                    *(__float8 *)(o + 0) = x0; *(__float8 *)(o + 8) = x1; *(__float8 *)(o + 16) = x2; *(__float8 *)(o + 24) = x3;
                    *(__float8 *)(o + 32) = x4; *(__float8 *)(o + 40) = x5; *(__float8 *)(o + 48) = x6; *(__float8 *)(o + 56) = x7;
                    if (two) { o += E_HD;
                        *(__float8 *)(o + 0) = y0; *(__float8 *)(o + 8) = y1; *(__float8 *)(o + 16) = y2; *(__float8 *)(o + 24) = y3;
                        *(__float8 *)(o + 32) = y4; *(__float8 *)(o + 40) = y5; *(__float8 *)(o + 48) = y6; *(__float8 *)(o + 56) = y7; }
                }
            }
            gAt[4] += __TSC - t1; t1 = __TSC;
            engDma2D((uint8_t *)E_OT, 256u, io + 0x600000 + hh * 256u, 8192u, 256u, N, 0, 0); engDmaWait();
            gAt[0] += __TSC - t1; t1 = __TSC;
        }
        t0 = __TSC;
    }
    gPh[1] += __TSC - tA;
}
/* DDR (weight window) -> L2 rows; the destination may hold dirty CPU lines from an earlier phase: write back + invalidate them first */
static void encLoad(const uint8_t *src, uint32_t sstride, void *dst, uint32_t rowBytes, uint32_t rows)
{
    CacheP_wbInv(dst, rows * rowBytes, CacheP_TYPE_L1D);
    engDma2D(src, sstride, (uint8_t *)dst, rowBytes, rowBytes, rows, 0, rows * rowBytes); engDmaWait();
}
static void encStore(const void *src, uint32_t rowBytes, uint8_t *dst, uint32_t dstride, uint32_t rows)
{
    engDma2D((const uint8_t *)src, rowBytes, dst, dstride, rowBytes, rows, 0, 0); engDmaWait();
}
static int encEmbed(uint32_t N)
{
    uint8_t *io = BLOB; uint32_t l, r0, m, rows, i, h, d; float *fs = E_FS; uint64_t t0;
    if (N == 0 || N > E_NMAX) return -10;
    memset(gPh, 0, sizeof(gPh));
    encLoad(io + 0xA0000, 256u, E_ROPE_L2, 256u, N);
    for (l = 0; l < E_L; l++) {
        const uint8_t *LB = BLOB + gELayerOff[l];
        const uint8_t *qkvT = LB, *oT = LB + 24u * E_T1, *guT = oT + 16u * E_T1, *dnT = guT + 128u * E_T1, *parG = dnT + 64u * E_T1;
        float *g1 = E_PAR, *g2 = E_PAR + E_D;
        encLoad(parG, 1024u, E_PAR, 1024u, 16u);
        /* phase A: norm + QKV + RoPE -> Q,K,V in DDR */
        for (r0 = 0; r0 < N; r0 += E_M) {
            rows = N - r0 < E_M ? N - r0 : E_M;
            encLoad(io + 0x100000 + (size_t)r0 * 8192u, 8192u, E_XB, 8192u, rows);
            t0 = __TSC;
            for (m = 0; m < rows; m++) rmsnormN(E_XB + m * E_D, g1, E_TMP + m * E_D, E_D, 1e-5f);
            encQuantRows(E_TMP, rows, E_D); gPh[3] += __TSC - t0;
            if (encLinear(0, E_A8, E_SA, rows, qkvT, E_D, 3072u, 128u, 0, E_QKV, 3072u)) return -20;
            t0 = __TSC;
            for (m = 0; m < rows; m++) {
                const float *cs = E_ROPE_L2 + (size_t)(r0 + m) * 64u;
                for (h = 0; h < E_H + E_KVH; h++) {
                    float *p = E_QKV + m * 3072u + h * 64u;
                    for (d = 0; d < 32; d += 8) {
                        __float8 x0 = *(__float8 *)(p + d), x1 = *(__float8 *)(p + d + 32), c = *(const __float8 *)(cs + d), sn = *(const __float8 *)(cs + 32 + d);
                        *(__float8 *)(p + d) = x0 * c - x1 * sn; *(__float8 *)(p + d + 32) = x1 * c + x0 * sn;
                    }
                }
            }
            gPh[4] += __TSC - t0;
            engDma2D((uint8_t *)E_QKV, 12288u, io + 0x300000 + (size_t)r0 * 8192u, 8192u, 8192u, rows, 0, 0); engDmaWait();
            engDma2D((uint8_t *)E_QKV + 8192, 12288u, io + 0x500000 + (size_t)r0 * 2048u, 2048u, 2048u, rows, 0, 0); engDmaWait();
            engDma2D((uint8_t *)E_QKV + 10240, 12288u, io + 0x580000 + (size_t)r0 * 2048u, 2048u, 2048u, rows, 0, 0); engDmaWait();
        }
        CacheP_wbInv(E_BIG, 0x38000u, CacheP_TYPE_L1D);
        encAttention(N, io);
        /* phase C: O proj + residual, MLP + residual */
        for (r0 = 0; r0 < N; r0 += E_M) {
            uint8_t *xr = io + 0x100000 + (size_t)r0 * 8192u;
            rows = N - r0 < E_M ? N - r0 : E_M;
            encLoad(xr, 8192u, E_XB, 8192u, rows);
            encLoad(io + 0x600000 + (size_t)r0 * 8192u, 8192u, E_TMP, 8192u, rows);
            t0 = __TSC; encQuantRows(E_TMP, rows, E_D); gPh[3] += __TSC - t0;
            if (encLinear(0, E_A8, E_SA, rows, oT, E_D, E_D, 128u, 2, E_XB, E_D)) return -21;
            t0 = __TSC;
            for (m = 0; m < rows; m++) rmsnormN(E_XB + m * E_D, g2, E_TMP + m * E_D, E_D, 1e-5f);
            encQuantRows(E_TMP, rows, E_D); gPh[3] += __TSC - t0;
            encStore(E_XB, 8192u, xr, 8192u, rows);                 /* park the residual: ACT needs the whole big region */
            if (encLinear(0, E_A8, E_SA, rows, guT, E_D, 2u * E_FF, 128u, 1, E_ACT, E_FF)) return -22;
            t0 = __TSC; encQuantRows(E_ACT, rows, E_FF); gPh[5] += __TSC - t0;
            encLoad(xr, 8192u, E_XB, 8192u, rows);
            if (encLinear(1, E_A8, E_SA, rows, dnT, E_FF, E_D, 32u, 2, E_XB, E_D)) return -23;
            encStore(E_XB, 8192u, xr, 8192u, rows);
        }
    }
    /* final norm + mean pooling + L2 normalize */
    encLoad(BLOB + gEFnOff, 1024u, E_PAR, 1024u, 8u);
    for (i = 0; i < E_D; i++) fs[i] = 0.0f;
    for (r0 = 0; r0 < N; r0 += E_M) {
        rows = N - r0 < E_M ? N - r0 : E_M;
        encLoad(io + 0x100000 + (size_t)r0 * 8192u, 8192u, E_XB, 8192u, rows);
        for (m = 0; m < rows; m++) {
            rmsnormN(E_XB + m * E_D, E_PAR, E_TMP, E_D, 1e-5f);
            for (i = 0; i < E_D; i += 8) *(__float8 *)(fs + i) += *(const __float8 *)(E_TMP + i);
        }
    }
    {   float ss = 0.f, inv = 1.0f / (float)N; __float8 acc = (__float8)(0.0f);
        for (i = 0; i < E_D; i += 8) { __float8 v = *(__float8 *)(fs + i) * (__float8)(inv); *(__float8 *)(fs + i) = v; acc += v * v; }
        ss = hsum8(acc); inv = 1.0f / sqrtf(ss);
        for (i = 0; i < E_D; i += 8) *(__float8 *)(fs + i) = *(__float8 *)(fs + i) * (__float8)(inv);
        engDma2D((uint8_t *)fs, 1024u, io + 0x90000, 1024u, 1024u, 8u, 0, 0); engDmaWait();
    }
    return 0;
}
__attribute__((unused)) static void encProbe(void)
{
    static const uint32_t sh[][3] = { {16, 2048, 128}, {16, 2048, 64}, {16, 2048, 32}, {16, 8192, 32}, {16, 8192, 64}, {32, 2048, 128}, {32, 8192, 32}, {8, 2048, 128}, {16, 4096, 128} };
    uint32_t i; static uint8_t hbuf[8192] __attribute__((aligned(128)));
    for (i = 0; i < sizeof(sh) / sizeof(sh[0]); i++) {
        uint32_t M = sh[i][0], K = sh[i][1], N = sh[i][2]; MMALIB_STATUS st;
        MMALIB_bufParams3D_t a = { MMALIB_INT8, K, M, (int32_t)K, 1, (int32_t)(K * M) };
        MMALIB_bufParams3D_t b = { MMALIB_INT8, N, K, (int32_t)N, 1, (int32_t)(K * N) };
        MMALIB_bufParams3D_t c = { MMALIB_INT8, N, M, (int32_t)N, 1, (int32_t)(N * M) };
        MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_InitArgs ia;
        memset(&ia, 0, sizeof(ia));
        ia.funcStyle = MMALIB_FUNCTION_OPTIMIZED; ia.shift = 8; ia.activationType = MMALIB_SATURATION; ia.pSatMax = 127; ia.pSatMin = -128;
        ia.bTranspose = MMALIB_LINALG_MATRIXMATRIXMULTIPLY_IXX_IXX_OXX_B_NON_TRANSPOSED;
        st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init_checkParams(hbuf, &a, &b, &c, &ia);
        if (st == MMALIB_SUCCESS) st = MMALIB_LINALG_matrixMatrixMultiply_ixX_ixX_oxX_init(hbuf, &a, &b, &c, &ia);
        Ipc_Trace_printf("probe M=%u K=%u N=%u -> %d\n", (unsigned)M, (unsigned)K, (unsigned)N, (int)st);
    }
}
static void engTask(void *arg0, void *arg1)
{
    volatile uint32_t *mb = MAILBOX; uint32_t i, last = 0;
    (void)arg0; (void)arg1;
    appLogWaitMsecs(4000u);
    Ipc_Trace_printf("eng: task started on " CORE_TAG "\n");
    {   /* clock estimate */
        uint64_t a = __TSC; appLogWaitMsecs(100u); gClk = (__TSC - a) * 10u;
        Ipc_Trace_printf("eng: clock ~%u MHz\n", (unsigned)(gClk / 1000000u));
    }
    if (engDmaInit() != 0) { Ipc_Trace_printf("eng: dma init failed\n"); return; }
    Ipc_Trace_printf("eng: rpmsg service register -> %d\n", (int)appRemoteServiceRegister("llm.engine", llmRpcHandler));
    Ipc_Trace_printf("eng: waiting for weights (magic in blob header)\n");
    for (;;) {
        uint32_t req;
        if (!gHdrOk) {
            const volatile uint32_t *hd = (const volatile uint32_t *)BLOB;
            if (hd[0] == 0x31434E45u && hd[1] == 1u && hd[2] == 16u && hd[3] == 2048u) {
                const volatile uint64_t *q = (const volatile uint64_t *)(BLOB + 64);
                for (i = 0; i < 16; i++) gELayerOff[i] = q[i];
                gEFnOff = q[16]; gEncMode = 1; gHdrOk = 1; mb[4] = 0; mb[9] = 0;
                Ipc_Trace_printf("eng: ENCODER weights found, layer0 @%x\n", (unsigned)gELayerOff[0]);
            } else if (engParseHeader()) {
                gEncMode = 0; gHdrOk = 1; mb[4] = 0; mb[9] = 0;
            } else { appLogWaitMsecs(500u); continue; }
        }
        mb[9]++;
        if (gRpcPend) { rpcService(); continue; }
        req = mb[0];
        if (req != mb[1] && req != last) {
            uint32_t np = mb[2], ng = mb[3], pos = 0, tok, out = 0; uint64_t tp, td; float sc = 0.f;
            if (np == 0 || np > 900u || np >= gTmax || ng > 500u) { mb[4] = 3; mb[1] = req; last = req; continue; }
            gPos = 0; mb[4] = 1; memset(gPh, 0, sizeof(gPh)); tp = __TSC; gDbg = (mb[11] == 0xD0D0u);
            tok = mb[16];
            for (i = 0; i < np; i++) {
                tok = mb[16 + i];
                engForward(tok, pos, i == np - 1u, &tok, &sc); pos++; gDbg = 0;
            }
            tp = __TSC - tp; td = __TSC;
            for (out = 0; out < ng; ) {
                mb[1100 + out] = tok; out++; mb[5] = out; mb[10] = (uint32_t)(int32_t)(sc * 1000.0f);
                if (tok == mb[8] || out >= ng || pos >= gTmax - 1u) break;
                engForward(tok, pos, 1, &tok, &sc); pos++;
            }
            td = __TSC - td;
            mb[6] = (uint32_t)(tp / 1000u); mb[7] = (uint32_t)(td / 1000u);
            Ipc_Trace_printf("eng: req %u done: prompt %u, generated %u tokens, prefill %u Mcyc, decode %u Mcyc (%u cyc/tok)\n",
                (unsigned)req, (unsigned)np, (unsigned)out, (unsigned)(tp / 1000000u), (unsigned)(td / 1000000u), (unsigned)(out > 1 ? td / (out - 1u) : 0));
            Ipc_Trace_printf("  phases: linear=%u attn=%u norm/quant=%u rope/kv=%u act=%u kvdma=%u rerank=%u (Mcyc, whole request)\n",
                (unsigned)(gPh[0] / 1000000u), (unsigned)(gPh[1] / 1000000u), (unsigned)(gPh[3] / 1000000u), (unsigned)(gPh[4] / 1000000u), (unsigned)(gPh[5] / 1000000u), (unsigned)(gPh[6] / 1000000u), (unsigned)(gPh[7] / 1000000u));
            mb[4] = 2; mb[1] = req; last = req;
        } else appLogWaitMsecs(5u);
    }
}

void llmEngineStart(void)
{
    app_rtos_task_params_t p;
    Ipc_Trace_printf("llmEngineStart called\n");
    appRtosTaskParamsInit(&p);
    p.priority = 3u; p.stack = gEngStack; p.stacksize = sizeof(gEngStack); p.taskfxn = &engTask;
    { app_rtos_task_handle_t t = appRtosTaskCreate(&p); Ipc_Trace_printf("llm_engine task create -> %s\n", t ? "ok" : "FAILED"); }
}
