#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# DDR -> L2 DMA bandwidth of the C7x cores, alone and at the same time (run on the board as root, a model must be loaded).
# usage: dma_bench.py [passes]
# Each core reads 256 MB of the weight window per pass, one DMA transfer in flight (like the engine), with several transfer shapes.
import os, sys, struct, select, threading

PRM = 416
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c7x_dev import CORES, engine_dev

def call(fd, cmd, words, timeout=600):
    body = struct.pack('<%dI' % len(words), *words).ljust(PRM, b'\0')
    os.write(fd, b'llm.engine'.ljust(64, b'\0') + struct.pack('<IIIi', cmd, 0, PRM, 0) + body)
    r, _, _ = select.select([fd], [], [], timeout)
    if not r: raise RuntimeError('rpmsg timeout')
    d = os.read(fd, 1024)
    status = struct.unpack('<i', d[76:80])[0]
    return status, struct.unpack('<%dI' % (PRM // 4), d[80:80 + PRM])

def bench(fd, rb, rows, off_mb, mb, passes, out, key):
    st, r = call(fd, 10, [rb, rows, off_mb, mb, passes])
    if st != 0 or r[0] >= 0xFFFFFFF0: out[key] = None; return
    cyc = r[0] | (r[1] << 32)
    out[key] = (r[2] * rb * rows, cyc)                    # bytes, cycles (1 GHz)

passes = int(sys.argv[1]) if len(sys.argv) > 1 else 40
fds = {c: os.open(engine_dev(c), os.O_RDWR) for c in CORES}
shapes = [(128, 2048, '128 B x 2048 rows (weight tile, 256 KB)'), (4096, 64, '4 KB x 64 rows (256 KB)'), (32768, 32, '32 KB x 32 rows (1 MB)')]
print('passes=%d, 256 MB per pass per core; core 0 reads window+0 MB, core 1 reads window+512 MB' % passes)
for rb, rows, name in shapes:
    res = {}
    for c in CORES:                                       # each core alone
        bench(fds[c], rb, rows, 512 * c, 256, passes, res, 'alone%d' % c)
    th = [threading.Thread(target=bench, args=(fds[c], rb, rows, 512 * c, 256, passes, res, 'both%d' % c)) for c in CORES]
    for t in th: t.start()
    for t in th: t.join()
    def gbs(k): b, cyc = res[k]; return b / (cyc / 1e9) / 1e9
    a0, a1, b0, b1 = gbs('alone0'), gbs('alone1'), gbs('both0'), gbs('both1')
    tot = (res['both0'][0] + res['both1'][0]) / (max(res['both0'][1], res['both1'][1]) / 1e9) / 1e9   # all bytes / longer run
    print('%-42s alone: c0 %.2f  c1 %.2f GB/s | together: c0 %.2f + c1 %.2f = %.2f GB/s (all bytes / longer run %.2f)' % (name, a0, a1, b0, b1, b0 + b1, tot))
