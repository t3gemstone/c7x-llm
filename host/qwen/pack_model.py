# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import sys, os, struct; sys.path.insert(0,HERE)
os.environ.setdefault('ALPHA','0.7')
from qemu2 import *
import ref_float
ref_float.emb=emb                        # the same float32 table; keep one copy
MARG=float(os.environ.get('MARG','0.5'))
import json
ch=json.load(open(HERE+'/chunks.json')); CAL=ch['calib']; TST=ch['test']
exec(open(HERE+'/texts.py').read())
NBD=64                                   # output columns per tile of down_proj (K = FF rows)
if not TIED: raise SystemExit('untied lm_head is not supported yet: the engine uses the embedding tiles for the output layer')
for nm,v,m in (('hidden_size',D,128),('q+k+v width',QKV,128),('2*intermediate_size',2*FF,128),('vocab_size',V,128),('hidden_size',D,NBD)):
    if v%m: raise SystemExit('%s=%d is not a multiple of %d'%(nm,v,m))
est=(L*((QKV//128+D//128+2*FF//128)*(D+5)*128+(D//NBD)*(FF+5)*NBD+(QKV+2*D)*4)+(V//128)*(D+5)*128+D*4)/2**20+1
print('model: L=%d D=%d FF=%d heads=%d/%d hd=%d vocab=%d -> blob about %d MiB'%(L,D,FF,H,KVH,HD,V,est))
M=build_calibrated(CAL[:12])               # = build(); fwd(cal=True) over CAL[:12]; smooth(); finalize(8), layer by layer
ops=('qkv','o','gu','down')
for l in M:
    for k in ops: M[l][k].mode='rec'
# final-norm lm_head module (no smoothing)
LM=QLin(emb,8,1,128); LM.finalize(8); LM.mode='rec'
for ids in CAL: fwd(ids,M)
def fwd_lm(ids):
    x=fwd(ids,M); LM(x*1.0,False) if False else None
    return x
hid=[]
for ids in CAL:
    x=fwd(ids,M); LM(x)  # fwd already applies final rms*fnw? (rms(x,fnw)) yes
for l in M:
    for k in ops:
        q=M[l][k]; q.sh=np.maximum(0,np.ceil(np.log2(np.maximum(q.rec*MARG,1)/127.0))).astype(np.uint8)
LM.sh=np.maximum(0,np.ceil(np.log2(np.maximum(LM.rec*MARG,1)/127.0))).astype(np.uint8)
print('shifts sample', M[0]['qkv'].sh, M[0]['down'].sh[:6], LM.sh[:8])
# ---- write blob ----
def tiles(w,nblk,b,sh):                  # per tile: [K rows int8][4 rows float32 b[nblk]][1 row: shift]
    K,N=w.shape; out_=[]
    w8=w.astype(np.int8)
    for j in range(N//nblk):
        out_.append(np.ascontiguousarray(w8[:,j*nblk:(j+1)*nblk]).tobytes())
        out_.append(b[j*nblk:(j+1)*nblk].astype(np.float32).tobytes())
        row=np.zeros(nblk,np.uint8); row[0]=int(sh[j]); out_.append(row.tobytes())
    return b''.join(out_)
HDR=0x100000; out=open(QDIR+'/model_c7x.bin','wb'); out.write(b'\0'*HDR)
layer_off=[]
def pad(f,al=4096):
    n=f.tell(); r=(-n)%al; f.write(b'\0'*r)
for l in range(L):
    pad(out); layer_off.append(out.tell()); m=M[l]
    for k,nb in (('qkv',128),('o',128),('gu',128),('down',NBD)): out.write(tiles(m[k].w,nb,m[k].b,m[k].sh))
    out.write(m['bias'].astype(np.float32).tobytes()); out.write(m['n1'].astype(np.float32).tobytes()); out.write(m['n2'].astype(np.float32).tobytes())
    pad(out)
pad(out); emb_off=out.tell(); out.write(tiles(LM.w,128,LM.b,LM.sh)); pad(out)
fn_off=out.tell(); out.write(fnw.astype(np.float32).tobytes()); pad(out)
end=out.tell()
# header v2 (see firmware/llm_engine.c): 16 u32 words | @64: emb_off, fn_off, end (u64) | @256: layer offsets (u64 x L)
out.seek(0); out.write(struct.pack('<10I2f4I',0x4C4C4D31,2,L,D,FF,V,H,KVH,HD,NBD,THETA,EPS,0,0,0,0))
out.write(struct.pack('<3Q',emb_off,fn_off,end)); out.seek(256); out.write(struct.pack('<%dQ'%L,*layer_off))
out.close(); print('blob',end/1e6,'MB; layer0',hex(layer_off[0]),'embed',hex(emb_off),'end',hex(end))
# ---- expected outputs of the emulator (o8 numerics, float attention, int8 lm_head + float rerank) ----
for l in M:
    for k in ops: M[l][k].mode='o8'
LM.mode='o8'
def logits_engine(ids):
    x=fwd(ids,M)[-1:]                           # normed hidden, float
    sa=np.abs(x).max()/127; a=np.round(x/sa).astype(np.float32)
    acc=(a@LM.wf()).astype(np.float64); shc=np.repeat(LM.sh,128)[None,:]
    y8=np.clip(np.floor(acc/2.0**shc+0.5),-128,127); sc8=(y8*2.0**shc*sa*LM.b[None,:])[0]
    cand=np.argsort(-sc8)[:32]
    fl=(x[0]@(LM.w[:,cand].astype(np.float64)*LM.b[cand][None,:]))
    return cand[np.argmax(fl)], cand, fl
agree=tot=0
for ids in TST[:6]:
    for n in range(100,len(ids),4):
        xf=ref_float.forward(ids[:n])[-1]; tf=int(xf.argmax()); te=int(logits_engine(ids[:n])[0]); agree+=(tf==te); tot+=1
print('engine-emulation next-token agreement vs float:',agree,'/',tot)
ids=tok.encode('The capital of France is').ids; te=logits_engine(ids)
print('prompt France ->',int(te[0]),tok.decode([int(te[0])]))
gen=[]; cur=list(ids)
for _ in range(8):
    nt=int(logits_engine(cur)[0]); gen.append(nt); cur.append(nt)
print('emulated greedy continuation:',gen,repr(tok.decode(gen)))
import json; json.dump({'prompt':ids,'gen':gen},open(QDIR+'/expected_france.json','w'))
