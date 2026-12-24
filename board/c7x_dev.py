#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Finds the /dev/rpmsgN character device of the llm.engine endpoint (port 21) of a C7x core.
The rpmsg numbering depends on the probe order at boot, so it is looked up in sysfs instead of being hard-coded.
core 0 = c71_0 (C7x_1, remoteproc 7e000000.dsp), core 1 = c71_1 (C7x_2, 7e200000.dsp); default from $C7X_CORE or 0."""
import os, glob
CORES = {0: '7e000000.dsp', 1: '7e200000.dsp'}

def engine_devs():
    """{core: '/dev/rpmsgN'} for every C7x core that exposes the remote-service endpoint (port 21). The stock EdgeAI firmware
    has this port too: a request to a core without the LLM firmware comes back with a non-zero status."""
    out = {}
    for d in glob.glob('/sys/class/rpmsg/rpmsg[0-9]*'):
        p = os.path.realpath(d + '/device')
        for c, name in CORES.items():
            if p.endswith('.21') and ('/' + name + '/') in p + '/':
                out[c] = '/dev/' + os.path.basename(d)
    return out

def engine_dev(core=None):
    core = int(os.environ.get('C7X_CORE', '0')) if core is None else core
    devs = engine_devs()
    if core not in devs:
        raise SystemExit('no llm.engine endpoint on C7x core %d (found: %s); is the LLM firmware running on it?' % (core, devs))
    return devs[core]
