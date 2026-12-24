# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import numpy as np, struct, sys
P=QDIR+'/model_c7x.bin'
mm=np.memmap(P,dtype=np.uint8,mode='r')
w=struct.unpack('<16I',bytes(mm[:64]))
if w[1]==1:          # header v1 (Qwen2.5-0.5B only)
    L,D,FF=w[2],w[3],w[4]; H,KVH,HD,NBD,THETA=14,2,64,64,1e6
    layer_off=struct.unpack('<24Q',bytes(mm[32:224])); emb_off,_,fn_off,_,end=struct.unpack('<5Q',bytes(mm[224:264]))
else:                # header v2
    L,D,FF,V,H,KVH,HD,NBD=w[2:10]; THETA=struct.unpack('<f',bytes(mm[40:44]))[0]
    emb_off,fn_off,end=struct.unpack('<3Q',bytes(mm[64:88])); layer_off=struct.unpack('<%dQ'%L,bytes(mm[256:256+8*L]))
KVD=KVH*HD; QKV=D+2*KVD
def tile_linear(off,K,N,nblk,a8,sa,shift_override=None):
    nb=N//nblk; tb=(K+5)*nblk; out=np.zeros(N,np.float32)
    for j in range(nb):
        t=np.asarray(mm[off+j*tb:off+(j+1)*tb])
        w=t[:K*nblk].view(np.int8).reshape(K,nblk).astype(np.float32)
        b=t[K*nblk:(K+4)*nblk].view(np.float32)
        sh=int(t[(K+4)*nblk])
        acc=a8.astype(np.float32)@w
        y8=np.clip(np.floor(acc/2.0**sh+0.5),-128,127)
        out[j*nblk:(j+1)*nblk]=y8*np.float32(sa*2.0**sh)*b
    return out
def quant(x):
    sa=max(np.abs(x).max()/127.0,1e-12); v=x/sa; return np.where(v>=0,np.floor(v+0.5),np.ceil(v-0.5)).astype(np.int8),np.float32(sa)
def rms(x,w): return x/np.sqrt((x*x).sum()/D+1e-6)*w
def embed(tok):
    tile=tok//128; col=tok%128; tb=(D+5)*128; t=np.asarray(mm[emb_off+tile*tb:emb_off+(tile+1)*tb])
    w=t[:D*128].view(np.int8).reshape(D,128)[:,col].astype(np.float32); b=t[D*128:(D+4)*128].view(np.float32)[col]; return w*b
def layer0_dbg(tok):
    x=embed(tok); d={0:x.copy()}
    LB=layer_off[0]; qkvT=LB; oT=qkvT+(QKV//128)*(D+5)*128; guT=oT+(D//128)*(D+5)*128; dnT=guT+(2*FF//128)*(D+5)*128; par=dnT+(D//NBD)*(FF+5)*NBD
    pr=np.asarray(mm[par:par+(QKV+2*D)*4]).view(np.float32); bias=pr[:QKV]; n1=pr[QKV:QKV+D]; n2=pr[QKV+D:QKV+2*D]
    h=rms(x,n1); d[1]=h.copy(); a8,sa=quant(h)
    qkv=tile_linear(qkvT,D,QKV,128,a8,sa); d[2]=qkv[:16].copy()
    qkv=qkv+bias                                  # RoPE at pos 0 is the identity
    d[3]=qkv[D:D+16].copy(); d[4]=qkv[D+KVD:D+KVD+16].copy()
    att=np.zeros(D,np.float32)                    # attention at pos 0: softmax over one key = 1 -> out = v of the head's group
    for hh in range(H): g=hh//(H//KVH); att[hh*HD:(hh+1)*HD]=qkv[D+KVD+g*HD:D+KVD+(g+1)*HD]
    d[5]=att[:16].copy(); a8,sa=quant(att); y=tile_linear(oT,D,D,128,a8,sa); x=x+y; d[6]=x[:16].copy()
    h=rms(x,n2); a8,sa=quant(h); gu=tile_linear(guT,D,2*FF,128,a8,sa); g=gu[:FF]; u=gu[FF:]
    act=(g/(1+np.exp(-g)))*u; d[7]=act[:16].copy(); a8,sa=quant(act); y=tile_linear(dnT,FF,D,NBD,a8,sa); d[8]=y[:16].copy(); x=x+y; d[9]=x[:16].copy()
    return d
if __name__=='__main__':
    d=layer0_dbg(785)
    import json; json.dump({k:[float(v) for v in a[:16]] for k,a in d.items()},open(WORK+'/dbg_ref.json','w'))
    for k in sorted(d): print(k,np.round(d[k][:6],4))
