# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import sys, os; sys.path.insert(0,HERE)
from qwen import *
from tokenizers import Tokenizer
import numpy as np
get=load(); tok=Tokenizer.from_file(QDIR+'/tokenizer.json')
emb=get('model.embed_tokens.weight'); fnw=get('model.norm.weight')
TILE=int(os.environ.get('TILE','128'))
ALPHA=float(os.environ.get('ALPHA','0.5')); SMOOTH=int(os.environ.get('SMOOTH','1'))

class QLin:
    """float W [N,K]; after finalize(): int8 weights per output column (bits=8) -> y = (a8@w8) * sa * b"""
    def __init__(s,W,abits=8,actq=1,tile=128): s.W=W.astype(np.float32); s.abits=abits; s.actq=actq; s.cmax=np.zeros(W.shape[1],np.float32); s.tile=min(tile,W.shape[0]); s.mode='f'; s.sh=None; s.rec=np.zeros(W.shape[0]//s.tile); s.recc=np.zeros(W.shape[0])
    def finalize(s,bits=8):
        if bits==8:                      # per output column, done in column blocks to bound the float64 temporaries (same result)
            N,K=s.W.shape; s.w=np.empty((K,N),np.int8); s.b=np.empty(N)
            for j in range(0,N,8192):
                Wt=s.W[j:j+8192].T.astype(np.float64)
                b=np.abs(Wt).max(0)/127.0+1e-12; s.w[:,j:j+8192]=np.clip(np.round(Wt/b),-128,127); s.b[j:j+8192]=b   # int8 storage, used as float32
        else:
            Wt=s.W.T.astype(np.float64)
            K,N=Wt.shape; Wg=Wt.reshape(K//32,32,N); sc=np.abs(Wg).max(1)/7.0+1e-12
            q=np.clip(np.round(Wg/sc[:,None,:]),-8,7); s.w=(q*sc[:,None,:]).reshape(K,N).astype(np.float32); s.b=np.ones(N)   # exact float emulation of per-column group-32 INT4
        s.W=None
    def wf(s): return s.w.astype(np.float32) if s.w.dtype==np.int8 else s.w
    def __call__(s,x,cal=False):
        if cal: s.cmax=np.maximum(s.cmax,np.abs(x).max(0).astype(np.float32)); return x@s.W.T.astype(np.float32)
        if s.actq:
            am=2**(s.abits-1)-1; sa=np.maximum(np.abs(x).max(1,keepdims=True)/am,1e-12); a=np.round(x/sa)
            acc=(a.astype(np.float32)@s.wf()).astype(np.float64)
            if s.mode=='rec': s.recc=np.maximum(s.recc,np.abs(acc).max(0))
            if s.mode=='rec': s.rec=np.maximum(s.rec,np.abs(acc).reshape(acc.shape[0],-1,s.tile).max((0,2)))
            if s.mode=='oc':
                st=np.maximum(s.recc*s.marg/127.0,1.0)[None,:]; acc=np.clip(np.floor(acc/st+0.5),-128,127)*st
            if s.mode=='o8':
                shc=np.repeat(s.sh,s.tile)[None,:]; acc=np.clip(np.floor(acc/2.0**shc+0.5),-128,127)*2.0**shc
            return acc*sa*s.b[None,:]
        return (x.astype(np.float32)@s.wf()).astype(np.float64)*s.b[None,:]

def build(bits=8,abits=None):
    return {l:build_layer(l,abits) for l in range(L)}

def build_layer(l,abits=None):
        abits=abits or {}
        p=f'model.layers.{l}.'
        qkv=np.concatenate([get(p+'self_attn.q_proj.weight'),get(p+'self_attn.k_proj.weight'),get(p+'self_attn.v_proj.weight')],0)
        gu=np.concatenate([get(p+'mlp.gate_proj.weight'),get(p+'mlp.up_proj.weight')],0)
        return dict(qkv=QLin(qkv,abits.get('qkv',8),1,TILE),o=QLin(get(p+'self_attn.o_proj.weight'),abits.get('o',8),1,TILE),gu=QLin(gu,abits.get('gu',8),1,TILE),
                  down=QLin(get(p+'mlp.down_proj.weight'),abits.get('down',8),1,min(TILE,64)),
                  n1=get(p+'input_layernorm.weight').copy(),n2=get(p+'post_attention_layernorm.weight').copy(),
                  bias=np.concatenate([get(p+f'self_attn.{n}_proj.bias') for n in 'qkv']).astype(np.float64))

def fwd(ids,M,cal=False):
    T=len(ids); x=emb[ids].astype(np.float64); c,s_=rope_tab(T); mask=np.triu(np.full((T,T),-1e30),1)
    for l in range(L): x=layer_fwd(x,M[l],c,s_,mask,cal)
    return rms(x,fnw)

def layer_fwd(x,m,c,s_,mask,cal=False):
        T=x.shape[0]; h=rms(x,m['n1'])
        qkv=m['qkv'](h,cal)+m['bias']
        q=rot(qkv[:,:D].reshape(T,H,HD),c,s_); k=rot(qkv[:,D:D+KVD].reshape(T,KVH,HD),c,s_); v=qkv[:,D+KVD:].reshape(T,KVH,HD)
        k=np.repeat(k,H//KVH,1); v=np.repeat(v,H//KVH,1)
        sc=np.einsum('thd,shd->hts',q,k)/np.sqrt(HD)+mask
        sc=np.exp(sc-sc.max(-1,keepdims=True)); sc/=sc.sum(-1,keepdims=True)
        o=np.einsum('hts,shd->thd',sc,v).reshape(T,D)
        x=x+m['o'](o,cal)
        h=rms(x,m['n2']); gu=m['gu'](h,cal); g,u=gu[:,:FF],gu[:,FF:]
        x=x+m['down']((g/(1+np.exp(-g)))*u,cal)
        return x

def build_calibrated(cal_ids,bits=8):
    """build() + fwd(cal=True) over cal_ids + smooth() + finalize(bits), one layer at a time: only one layer is in float32
    (memory: int8 weights + one layer), and the results are the same as doing each step for all layers."""
    xs=[]
    for ids in cal_ids:
        T=len(ids); c,s_=rope_tab(T); xs.append([emb[ids].astype(np.float64),c,s_,np.triu(np.full((T,T),-1e30),1)])
    M={}
    for l in range(L):
        m=build_layer(l)
        for st in xs: st[0]=layer_fwd(st[0],m,st[1],st[2],st[3],True)
        smooth_layer(m)
        for k in ('qkv','o','gu','down'): m[k].finalize(bits)
        M[l]=m
    return M

def smooth(M):
    for l in range(L): smooth_layer(M[l])

def smooth_layer(m):
        def sv(cmax,W): return np.maximum(cmax,1e-5)**ALPHA/np.maximum(np.abs(W).max(0),1e-5)**(1-ALPHA)
        # qkv / gu: inputs come from RMSNorm * gamma -> fold 1/s into gamma
        for lin,nk in (('qkv','n1'),('gu','n2')):
            q=m[lin]; s=sv(q.cmax,q.W); m[nk]=m[nk]/s; q.W=q.W*s[None,:]
        # o: channel (h,d); share scale over the 7 q-heads of a kv group; fold into v_proj rows + bias
        q=m['o']; cm=q.cmax.reshape(KVH,H//KVH,HD).max(1); wm=np.abs(q.W).max(0).reshape(KVH,H//KVH,HD).max(1)
        s=(np.maximum(cm,1e-5)**ALPHA/np.maximum(wm,1e-5)**(1-ALPHA)).reshape(KVH*HD)
        sf=np.repeat(s.reshape(KVH,1,HD),H//KVH,1).reshape(D)
        q.W=q.W*sf[None,:]; m['qkv'].W[D+KVD:,:]/=s[:,None]; m['bias'][D+KVD:]/=s
        # down: input silu(g)*u, fold 1/s into up_proj rows
        q=m['down']; s=sv(q.cmax,q.W); q.W=q.W*s[None,:]; m['gu'].W[FF:,:]/=s[:,None]
