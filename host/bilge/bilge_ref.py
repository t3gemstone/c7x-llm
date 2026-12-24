# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
# Own numpy implementation of Bilge-embedding-1B (Llama arch, BIDIRECTIONAL attention, llama3 rope scaling, mean pool + L2 norm)
import sys, json, struct, numpy as np
from tokenizers import Tokenizer
DIR=WORK+'/bilge_model/'
D=2048; H=32; KVH=8; HD=64; FF=8192; L=16; EPS=1e-5; THETA=500000.0
def loader(path=DIR+'model.safetensors'):
    f=open(path,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); base=8+n
    mm=np.memmap(path,dtype=np.uint8,mode='r')
    def get(k):
        m=h[k]; a,b=m['data_offsets']; u=np.frombuffer(mm[base+a:base+b],dtype=np.uint16).astype(np.uint32)<<16
        return u.view(np.float32).reshape(m['shape'])
    return get
def inv_freq():
    inv=1.0/(THETA**(np.arange(0,HD,2)/HD)); factor,low,high,orig=32.0,1.0,4.0,8192.0
    wl=2*np.pi/inv; out=np.where(wl>orig/low,inv/factor,inv)
    smooth=(orig/wl-low)/(high-low); mid=(1-smooth)*inv/factor+smooth*inv
    return np.where((wl<=orig/low)&(wl>=orig/high),mid,out)
def rms(x,w): return x/np.sqrt((x*x).mean(-1,keepdims=True)+EPS)*w
def rot(x,c,s):
    x1,x2=x[...,:HD//2],x[...,HD//2:]; c=c[:,None,:]; s=s[:,None,:]
    return np.concatenate([x1*c-x2*s,x2*c+x1*s],-1)
tok=Tokenizer.from_file(DIR+'tokenizer.json')
def encode_ids(text): return tok.encode(text).ids
def forward_hidden(ids,get,layer_hook=None):
    T=len(ids); x=get('embed_tokens.weight')[ids].copy()
    ang=np.outer(np.arange(T),inv_freq()); c,s=np.cos(ang),np.sin(ang)
    for l in range(L):
        p='layers.%d.'%l
        h=rms(x,get(p+'input_layernorm.weight'))
        q=(h@get(p+'self_attn.q_proj.weight').T).reshape(T,H,HD); k=(h@get(p+'self_attn.k_proj.weight').T).reshape(T,KVH,HD); v=(h@get(p+'self_attn.v_proj.weight').T).reshape(T,KVH,HD)
        q=rot(q,c,s); k=rot(k,c,s); k=np.repeat(k,H//KVH,1); v=np.repeat(v,H//KVH,1)
        sc=np.einsum('thd,shd->hts',q,k)/np.sqrt(HD)                 # no mask: bidirectional
        sc=np.exp(sc-sc.max(-1,keepdims=True)); sc/=sc.sum(-1,keepdims=True)
        o=np.einsum('hts,shd->thd',sc,v).reshape(T,D)
        x=x+o@get(p+'self_attn.o_proj.weight').T
        h=rms(x,get(p+'post_attention_layernorm.weight'))
        g=h@get(p+'mlp.gate_proj.weight').T; u=h@get(p+'mlp.up_proj.weight').T
        x=x+((g/(1+np.exp(-g)))*u)@get(p+'mlp.down_proj.weight').T
        if layer_hook: layer_hook(l,x)
    return rms(x,get('norm.weight'))
def embed(text,get):
    e=forward_hidden(encode_ids(text),get).mean(0); return e/np.linalg.norm(e)
if __name__=='__main__':
    get=loader()
    Q="Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
    qs=["Grip aşısı ne sıklıkla yaptırılmalı?","Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?"]
    ds=["Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.","Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.","Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.","Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir."]
    qe=np.stack([embed(Q+q,get) for q in qs]); de=np.stack([embed(' '+d,get) for d in ds])
    print(np.round(qe@de.T,4)); print('README: [[0.6478 0.3988 0.1509 0.1429] [0.1356 0.0972 0.5925 0.4269]]')
