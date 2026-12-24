#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
# usage: chat.py "prompt text" [n_gen]   (host tokenizes, board C7x generates, host decodes)
import sys, json
sys.path.insert(0,HERE+'/..'); from c7x_board import run_board_script
from tokenizers import Tokenizer
tok=Tokenizer.from_file(QDIR+'/tokenizer.json')
text=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 32
ids=tok.encode(text).ids
req=json.dumps({'prompt':ids,'n_gen':n,'eos':151643})
out=run_board_script("rpc_client.py",req)
r=json.loads(out)
if 'error' in r: print(r); sys.exit(1)
gen=r['tokens']; ms=0
print(text+tok.decode(gen)); print('--- %d prompt tok, %d gen tok, wall %.1fs via rpmsg'%(len(ids),len(gen),r['wall_s']))
