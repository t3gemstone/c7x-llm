#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Writes the raw bf16 `embed_tokens.weight` tensor of a safetensors checkpoint to a flat file (the A53 side does the token lookup from it).
usage: export_embed.py [model.safetensors] [out.bin]     defaults: $C7X_WORK/bilge_model/model.safetensors -> $C7X_WORK/bilge/embed_bf16.bin"""
import sys, os, json, struct
WORK=os.environ.get('C7X_WORK',os.path.expanduser('~/c7x-llm-work'))
src=sys.argv[1] if len(sys.argv)>1 else WORK+'/bilge_model/model.safetensors'
dst=sys.argv[2] if len(sys.argv)>2 else WORK+'/bilge/embed_bf16.bin'
with open(src,'rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); m=h['embed_tokens.weight']
    if m['dtype']!='BF16': raise SystemExit('expected BF16, got '+m['dtype'])
    a,b=m['data_offsets']; f.seek(8+n+a); data=f.read(b-a)
os.makedirs(os.path.dirname(dst),exist_ok=True); open(dst,'wb').write(data)
print('wrote',dst,len(data),'bytes, shape',m['shape'])
