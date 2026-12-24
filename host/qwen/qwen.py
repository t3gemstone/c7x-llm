# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import json, struct, numpy as np
CFG=json.load(open(QDIR+'/config.json'))     # model dimensions come from the HF config (any Qwen2-family size)
D=CFG['hidden_size']; H=CFG['num_attention_heads']; KVH=CFG['num_key_value_heads']; HD=CFG.get('head_dim') or D//H
FF=CFG['intermediate_size']; L=CFG['num_hidden_layers']; V=CFG['vocab_size']; EPS=CFG.get('rms_norm_eps',1e-6); THETA=CFG.get('rope_theta',1e6)
KVD=KVH*HD; QKV=D+2*KVD
TIED=CFG.get('tie_word_embeddings',True)
def load(path=QDIR+'/model.safetensors'):
    f=open(path,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
    mm=np.memmap(path,dtype=np.uint8,mode='r')
    def get(k):
        m=h[k]; a,b=m['data_offsets']; u=np.frombuffer(mm[base+a:base+b],dtype=np.uint16).astype(np.uint32)<<16
        return u.view(np.float32).reshape(m['shape'])
    return get
def rms(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+EPS)*w
def rope_tab(T):
    inv=1.0/(THETA**(np.arange(0,HD,2)/HD)); ang=np.outer(np.arange(T),inv); return np.cos(ang),np.sin(ang)
def rot(x,c,s):  # x [T,heads,HD], rotate_half
    x1,x2=x[...,:HD//2],x[...,HD//2:]; c=c[:,None,:]; s=s[:,None,:]
    return np.concatenate([x1*c-x2*s,x2*c+x1*s],-1)
