#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# makes every running engine re-read the blob header in the weight window (after loading another model)
import os, sys, struct, select
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c7x_dev import engine_devs
devs = engine_devs()
if not devs: raise SystemExit('rescan: no llm.engine endpoint found')
for core, dev in sorted(devs.items()):
    r = os.open(dev, os.O_RDWR)
    os.write(r, b'llm.engine'.ljust(64, b'\0') + struct.pack('<IIIi', 9, 0, 416, 0) + b'\0' * 416)
    s, _, _ = select.select([r], [], [], 60)
    st = struct.unpack('<i', os.read(r, 1024)[76:80])[0] if s else None; os.close(r)
    # port 21 is TI's generic remote-service port: the stock EdgeAI firmware has it too and answers with an error status
    print('rescan ok' if st == 0 else 'rescan timeout' if st is None else 'no llm.engine service (status %d, stock firmware?)' % st, '(core %d, %s)' % (core, dev))
