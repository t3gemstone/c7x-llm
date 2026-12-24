# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import pydoc, random, json, sys
sys.path.insert(0,HERE)
from tokenizers import Tokenizer
tok=Tokenizer.from_file(QDIR+'/tokenizer.json')
mods=['argparse','collections','datetime','json','os','re','subprocess','threading','unittest','logging','socket','sqlite3','itertools','functools','random','statistics','textwrap','urllib.request','email','http.client','csv','heapq','bisect','decimal','fractions','pathlib','shutil','tempfile','zipfile','tarfile','string','typing','dataclasses','enum','abc','contextlib','asyncio','queue','sched','calendar']
random.seed(1); chunks=[]
for m in mods:
    try: t=pydoc.render_doc(m,renderer=pydoc.plaintext)
    except Exception: continue
    ids=tok.encode(t).ids
    for _ in range(2):
        if len(ids)<200: break
        s=random.randrange(0,len(ids)-128); chunks.append(ids[s:s+128])
random.shuffle(chunks)
json.dump({'calib':chunks[:50],'test':chunks[50:66]},open(HERE+'/chunks.json','w'))
print(len(chunks))
