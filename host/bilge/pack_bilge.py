# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
# Pack Bilge-embedding-1B into the ENC1 blob (INT8 SmoothQuant, tiles [K rows][4 rows f32 b][1 row shift], padded to 1 KB)
import sys, os, json, struct; sys.path.insert(0,HERE)
os.environ['MODE']='f'; os.environ['SMOOTH']='1'
import numpy as np
import bilge_q as bq
from bilge_ref import *
OUT=WORK+'/bilge/model_enc1.bin'; HDR=0x800000; TMAXE=256
get=bq.get
bq.collect(); bq.build()
bq.MODE='rec'
for t in bq.calib: bq.embq(t)
bq.MODE='o8'
TIL={'qkv':128,'o':128,'gu':128,'d':32}
def tile_bytes(K,n): return ((K+5)*n+1023)//1024*1024
def shift_of(key,j):
    m=bq.TILES[(key,j)]; return max(int(np.ceil(np.log2(max(m,1)*(1+bq.MARG)/127.0))),0)
def tile(w8,b,sh,j0,n,K):
    t=w8[:,j0:j0+n].astype(np.int8).tobytes()+b[j0:j0+n].astype(np.float32).tobytes()
    row=np.zeros(n,np.uint8); row[0]=min(sh,15); t+=row.tobytes()
    return t.ljust(tile_bytes(K,n),b'\0')
os.makedirs(os.path.dirname(OUT),exist_ok=True)
f=open(OUT,'wb'); f.write(b'\0'*HDR)
layer_off=[]; maxsh=0
for l in range(L):
    f.write(b'\0'*((-f.tell())%4096)); layer_off.append(f.tell()); m=bq.Lq[l]
    for key,K in (('qkv',D),('o',D)):
        w8,b=m[key]; n=TIL[key]
        for j in range(0,w8.shape[1],n):
            sh=shift_of((l,key),j); maxsh=max(maxsh,sh); f.write(tile(w8,b,sh,j,n,K))
    w8,b=m['gu']                                  # interleave gate tile j, up tile j
    for j in range(0,FF,128):
        for base in (0,FF):
            sh=shift_of((l,'gu'),base+j); maxsh=max(maxsh,sh); f.write(tile(w8,b,sh,base+j,128,D))
    w8,b=m['d']
    for j in range(0,D,32):
        sh=shift_of((l,'d'),j); maxsh=max(maxsh,sh); f.write(tile(w8,b,sh,j,32,FF))
    f.write(m['g1'].astype(np.float32).tobytes()+m['g2'].astype(np.float32).tobytes())
    print('layer',l,'done',flush=True)
f.write(b'\0'*((-f.tell())%4096)); fn_off=f.tell(); f.write(get('norm.weight').astype(np.float32).tobytes()); f.write(b'\0'*((-f.tell())%4096)); end=f.tell()
ang=np.outer(np.arange(TMAXE),inv_freq()).astype(np.float32); rope=np.concatenate([np.cos(ang),np.sin(ang)],1).astype(np.float32)   # [pos][cos32|sin32]
f.seek(0); f.write(struct.pack('<9I',0x31434E45,1,L,D,FF,H,KVH,HD,TMAXE)); f.seek(64); f.write(struct.pack('<16Q',*layer_off)); f.write(struct.pack('<2Q',fn_off,end))
f.seek(0xA0000); f.write(rope.tobytes()); f.close()
print('blob MB',end/1e6,'max shift',maxsh,'layer0',hex(layer_off[0]),'fn',hex(fn_off))
# expected embeddings (emulator, same quantization) + token ids
Q="Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
texts=[Q+"Grip aşısı ne sıklıkla yaptırılmalı?",Q+"Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?"]+[' '+d for d in ["Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.","Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.","Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.","Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir."]]
exp=np.stack([bq.embq(t) for t in texts]); fl=np.stack([embed(t,get) for t in texts])
np.save(WORK+'/bilge/expected_emb.npy',exp)
json.dump({'texts':texts,'ids':[encode_ids(t) for t in texts]},open(WORK+'/bilge/test_texts.json','w'))
print('cos(o8 emu, float):',np.round((exp*fl).sum(1),4)); print(np.round(exp[:2]@exp[2:].T,4))
