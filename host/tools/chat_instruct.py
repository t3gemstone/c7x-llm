#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
# Interactive chat with a Qwen2.5-Instruct model (0.5B or 1.5B, whichever is loaded) on the C7x.
#  - KV cache stays on the device between turns (only new tokens are processed)
#  - history is saved to ~/.c7x_chat_history.json after every turn; start with --resume to continue it
#  - when the context (1024 tokens) would overflow, the oldest turns are dropped and the rest is re-fed
# usage: chat_instruct.py [--resume] ["system prompt"]
import sys, json, subprocess, os
sys.path.insert(0,HERE+'/..'); from c7x_board import run_board_script
from tokenizers import Tokenizer
tok=Tokenizer.from_file(os.environ.get('C7X_INSTRUCT_DIR',WORK+'/model_instruct')+'/tokenizer.json')
IM_END=151645; MAXGEN=int(os.environ.get('C7X_MAXGEN','200')); BUDGET=int(os.environ.get('C7X_BUDGET','1000'))          # BUDGET: max tokens in device context (TMAX 1024 - margin)
HIST=os.path.expanduser('~/.c7x_chat_history.json')
args=[a for a in sys.argv[1:] if a!='--resume']; resume='--resume' in sys.argv[1:]
SYSTEM=args[0] if args else "You are a helpful assistant."
def rpc(ids,n,keep):
    req=json.dumps({'prompt':ids,'n_gen':n,'eos':IM_END,'keep':keep})
    o=run_board_script('rpc_client.py',req)
    return json.loads(o)
def head(): return "<|im_start|>system\n%s<|im_end|>\n"%SYSTEM
def turns_text(turns): return "".join("<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n"%(u,a) for u,a in turns)
def ntok(t): return len(tok.encode(t).ids)
turns=[]; used=0; synced=False        # synced: device KV matches `turns` (+ pending im_end)
if resume and os.path.exists(HIST):
    d=json.load(open(HIST)); turns=[tuple(x) for x in d['turns']]; SYSTEM=d.get('system',SYSTEM)
    print("(gecmis yuklendi: %d tur; cihaza yeniden besleniyor ...)"%len(turns))
print("Qwen2.5-Instruct on C7x. Bos satir/Ctrl-D: cikis, '/yeni': yeni konusma, '/gecmis': gecmisi goster.")
while True:
    try: q=input("\nSiz> ").strip()
    except EOFError: break
    if not q: break
    if q=='/yeni': turns=[]; synced=False; used=0; print('(yeni konusma)'); continue
    if q=='/gecmis':
        for u,a in turns: print("Siz>",u,"\nModel>",a)
        print("(%d tur, ~%d token)"%(len(turns),ntok(head()+turns_text(turns)))); continue
    user_seg="<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"%q
    # drop oldest turns while the rebuilt context would not leave room for answer
    dropped=0
    while turns and ntok(head()+turns_text(turns)+user_seg)+MAXGEN>BUDGET: turns.pop(0); dropped+=1; synced=False
    if dropped: print("(baglam doldu: en eski %d tur unutuldu)"%dropped)
    if not synced:
        ids=tok.encode(head()+turns_text(turns)+user_seg).ids; r=rpc(ids,MAXGEN,False)   # reset + full re-feed
    else:
        ids=tok.encode("<|im_end|>\n"+user_seg).ids; r=rpc(ids,MAXGEN,True)             # close previous assistant turn (im_end was generated, not fed)
    if 'error' in r: print(r); synced=False; continue
    t=r['tokens']; end=bool(t) and t[-1]==IM_END; ans=tok.decode(t[:-1] if end else t).strip()
    print("Model>",ans,"  [%d token, %.1fs]"%(len(t),r['wall_s']))
    turns.append((q,ans)); synced=end            # truncated answer (no im_end): device state is not a clean turn -> re-feed next time
    json.dump({'system':SYSTEM,'turns':turns},open(HIST,'w'),ensure_ascii=False)
