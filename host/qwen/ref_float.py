# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import sys; sys.path.insert(0,HERE)
from qwen import *
from tokenizers import Tokenizer
get=load(); tok=Tokenizer.from_file(QDIR+'/tokenizer.json')
emb=get('model.embed_tokens.weight')
def forward(ids, mats=None):
    T=len(ids); x=emb[ids].copy(); c,s=rope_tab(T)
    mask=np.triu(np.full((T,T),-1e30,np.float32),1)
    for l in range(L):
        p=f'model.layers.{l}.'
        h=rms(x,get(p+'input_layernorm.weight'))
        q=h@get(p+'self_attn.q_proj.weight').T+get(p+'self_attn.q_proj.bias')
        k=h@get(p+'self_attn.k_proj.weight').T+get(p+'self_attn.k_proj.bias')
        v=h@get(p+'self_attn.v_proj.weight').T+get(p+'self_attn.v_proj.bias')
        q=rot(q.reshape(T,H,HD),c,s); k=rot(k.reshape(T,KVH,HD),c,s); v=v.reshape(T,KVH,HD)
        k=np.repeat(k,H//KVH,1); v=np.repeat(v,H//KVH,1)
        sc=np.einsum('thd,shd->hts',q,k)/np.sqrt(HD)+mask
        sc=np.exp(sc-sc.max(-1,keepdims=True)); sc/=sc.sum(-1,keepdims=True)
        o=np.einsum('hts,shd->thd',sc,v).reshape(T,D)
        x=x+o@get(p+'self_attn.o_proj.weight').T
        h=rms(x,get(p+'post_attention_layernorm.weight'))
        g=h@get(p+'mlp.gate_proj.weight').T; u=h@get(p+'mlp.up_proj.weight').T
        x=x+((g/(1+np.exp(-g)))*u)@get(p+'mlp.down_proj.weight').T
    x=rms(x,get('model.norm.weight'))
    return x@emb.T
if __name__=='__main__':
    ids=tok.encode('The capital of France is').ids
    lg=forward(ids)[-1]; top=np.argsort(-lg)[:5]
    print([ (int(t),tok.decode([int(t)]),round(float(lg[t]),2)) for t in top])
