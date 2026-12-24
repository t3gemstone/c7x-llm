#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Resize the 'vision_apps_shared-memories' carveout (0x8A0000000, 512 MB in the stock EdgeAI overlay) in a copy of the overlay.
usage: make_overlay.py in.dtbo out.dtbo SIZE_MB      SIZE_MB: 512..1536, multiple of 2 (1536 = up to the end of DDR at 0x900000000)
Only this one 32-bit size cell changes (see docs/SETUP.md). The weights window must fit: 1024 for Qwen2.5-0.5B + Bilge-embedding-1B,
1536 for Qwen2.5-1.5B. Linux loses the same amount of RAM."""
import sys
if len(sys.argv)!=4: raise SystemExit(__doc__)
mb=int(sys.argv[3])
if not (512<=mb<=1536 and mb%2==0): raise SystemExit('SIZE_MB must be 512..1536 and even')
d=bytearray(open(sys.argv[1],'rb').read())
pat=bytes.fromhex('00000008a0000000'+'00000000'+'20000000')
if d.count(pat)!=1: raise SystemExit('expected exactly one 512 MB carveout reg entry at 0x8A0000000 (use the stock overlay), found %d'%d.count(pat))
i=d.index(pat); d[i+12:i+16]=(mb<<20).to_bytes(4,'big'); open(sys.argv[2],'wb').write(d); print('ok: carveout 0x20000000 -> 0x%08x (%d MB)'%(mb<<20,mb))
