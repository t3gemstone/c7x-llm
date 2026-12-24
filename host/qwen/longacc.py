# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import sys, os, json
sys.path.insert(0,HERE+'/..'); from c7x_board import run_board_script
sys.path.insert(0,HERE)
from ref_float import *
chunks=json.load(open(HERE+'/chunks.json'))['test'][:int(os.environ.get('C7X_ACC_CHUNKS','16'))]   # C7X_ACC_CHUNKS: fewer chunks for big models
cuts=[16,32,48,64,80,96,112,127]
tot=agree=top5=0; res=[]
for ci,ch in enumerate(chunks):
    ids=ch if isinstance(ch[0],int) else tok.encode(ch).ids
    ids=ids[:128]; lg=forward(ids)
    for n in cuts:
        pr=ids[:n]; ft=int(np.argmax(lg[n-1])); rank=None
        req=json.dumps({'prompt':pr,'n_gen':1,'eos':-1})
        o=run_board_script('client.py',req)
        ct=json.loads(o)['tokens'][0]; rank=int((lg[n-1]>lg[n-1][ct]).sum())
        tot+=1; agree+=(ct==ft); top5+=(rank<5); res.append((ci,n,ft,ct,rank))
    print(ci,'running agree %d/%d top5 %d'%(agree,tot,top5),flush=True)
print('FINAL top1 agree %d/%d = %.3f ; c7x token within float top5: %.3f'%(agree,tot,agree/tot,top5/tot))
print('worst ranks',sorted([r[4] for r in res])[-8:])
