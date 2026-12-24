#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# board-side (root): python3 bilge_client.py '<json {"ids":[...]}>' -> embedding via C7x. Embedding table lookup (bf16) on the A53, X written to the C7x window.
import os, sys, mmap, struct, json, select, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c7x_dev import engine_dev
WIN=0x8A0000000; WSZ=0x900000
fd=os.open('/dev/mem',os.O_RDWR|os.O_SYNC); m=mmap.mmap(fd,WSZ,mmap.MAP_SHARED,mmap.PROT_READ|mmap.PROT_WRITE,offset=WIN)
D=2048; HOME=('/home/'+os.environ['SUDO_USER']) if os.environ.get('SUDO_USER') else os.path.expanduser('~')
tab=open(HOME+'/embed_bf16.bin','rb')   # raw bf16 embed_tokens.weight (see docs/SETUP.md)
def rows(ids):
    out=bytearray()
    for t in ids:
        tab.seek(t*D*2); raw=tab.read(D*2); f=bytearray(D*4); f[2::4]=raw[0::2]; f[3::4]=raw[1::2]; out+=f
    return bytes(out)
def rpc(N):
    r=os.open(engine_dev(),os.O_RDWR)
    body=struct.pack('<I',N).ljust(416,b'\0'); os.write(r,b'llm.engine'.ljust(64,b'\0')+struct.pack('<IIIi',3,0,416,0)+body)
    s,_,_=select.select([r],[],[],300)
    if not s: raise SystemExit(json.dumps({'error':'rpmsg timeout'}))
    d=os.read(r,1024); os.close(r); st=struct.unpack('<i',d[76:80])[0]; rc=struct.unpack('<i',d[80:84])[0]; return st,rc
req=json.loads(sys.argv[1]); res=[]
for ids in req['ids']:
    N=len(ids); x=rows(ids); m[0x100000:0x100000+len(x)]=x
    t0=time.time(); st,rc=rpc(N); dt=time.time()-t0
    if st!=0 or rc!=0: print(json.dumps({'error':'engine','status':st,'rc':rc})); sys.exit(1)
    res.append({'emb':list(struct.unpack('<%df'%D,m[0x90000:0x90000+D*4])),'sec':round(dt,3),'n':N})
print(json.dumps(res))
