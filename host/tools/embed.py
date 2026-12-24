#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
# Bilge-embedding-1B on the C7x.  (model must be loaded: task board:model NAME=model_enc1.bin)
#   embed.py sts "metin a" "metin b" ...        -> pairwise cosine similarity (same prompt for all)
#   embed.py search "soru" "doküman 1" "doküman 2" ...   -> ranks documents for the question
#   embed.py file "soru" dosya.pdf|dosya.txt [kaç sonuç]  -> dosyayı parçalara böler, soruya en yakın parçaları listeler
import sys, json, subprocess, numpy as np
sys.path.insert(0,HERE+'/..'); from c7x_board import run_board_script, warn_exit
from tokenizers import Tokenizer
if not _os.path.isfile(WORK+'/bilge_model/tokenizer.json'):
    warn_exit('Bilge tokenizer not found: %s/bilge_model/tokenizer.json (C7X_WORK=%s).\n  hint: put the Hugging Face directory of Bilge-embedding-1B there (docs/SETUP.md), or set C7X_WORK'%(WORK,WORK))
tok=Tokenizer.from_file(WORK+'/bilge_model/tokenizer.json')
P={'query':"Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: ",'document':" ",'sts':"Yönerge: Anlamsal olarak benzer metni getirin\nSorgu: "}
def embed(texts):
    ids=[tok.encode(t).ids[:128] for t in texts]
    o=run_board_script('bilge_client.py',json.dumps({'ids':ids}))
    try: r=json.loads(o)
    except ValueError: warn_exit('unexpected answer from the board: %s'%o[:200])
    if isinstance(r,dict):
        if r.get('rc')==-99: warn_exit('the C7x engine has no Bilge model loaded (another model is in the weights window).\n  hint: task board:model NAME=model_enc1.bin')
        if r.get('error')=='rpmsg timeout': warn_exit('the C7x engine did not answer (rpmsg timeout).\n  hint: task board:status; if the engine task did not start, task board:reboot')
        warn_exit('the C7x engine returned an error: %s\n  hint: task board:status'%json.dumps(r))
    return np.array([x['emb'] for x in r]), sum(x['sec'] for x in r)
if len(sys.argv)<4: raise SystemExit(__doc__)
import re, os
mode,args=sys.argv[1],sys.argv[2:]
if mode=='sts':
    e,t=embed([P['sts']+a for a in args]); S=e@e.T
    for i,a in enumerate(args): print(' '.join('%.3f'%v for v in S[i]),'  ',a[:50])
elif mode=='search':
    e,t=embed([P['query']+args[0]]+[P['document']+d for d in args[1:]]); s=e[1:]@e[0]
    for k in np.argsort(-s): print('%.3f  %s'%(s[k],args[1+k][:90]))
elif mode=='file':
    path=args[1]; top=int(args[2]) if len(args)>2 else 5
    if path.lower().endswith('.pdf'): text=subprocess.run(['pdftotext','-layout',path,'-'],capture_output=True,text=True).stdout
    else: text=open(path,encoding='utf-8',errors='ignore').read()
    words=re.sub(r'\s+',' ',text).split(' '); chunks=[]; i=0
    while i<len(words):                      # ~60 words per chunk, 15 words overlap, must stay under 128 tokens
        c=' '.join(words[i:i+60]); 
        while len(tok.encode(c).ids)>120: c=c[:int(len(c)*0.9)]
        chunks.append(c); i+=45
    print('(%d parça, her biri ~60 kelime; C7x ile hesaplanıyor ...)'%len(chunks), file=sys.stderr)
    import hashlib; os.makedirs(os.path.expanduser('~/.c7x_embed_cache'),exist_ok=True)
    cf=os.path.expanduser('~/.c7x_embed_cache/%s.npy'%hashlib.sha1((path+str(os.path.getmtime(path))+str(len(chunks))).encode()).hexdigest())
    if os.path.exists(cf): de=np.load(cf); print('(parça vektörleri önbellekten)',file=sys.stderr); qe,t=embed([P['query']+args[0]])
    else:
        e,t=embed([P['query']+args[0]]+[P['document']+c for c in chunks]); qe,de=e[:1],e[1:]; np.save(cf,de)
    s=de@qe[0]
    for k in np.argsort(-s)[:top]: print('%.3f  [parça %d]  %s\n'%(s[k],k,chunks[k][:300]))
    args=chunks
print('(C7x süresi: %.1fs, %d metin)'%(t,len(args) if mode=='sts' else len(args)))
