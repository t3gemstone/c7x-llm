#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# board-side RPMsg client (run as root): reads JSON request on argv[1]: {"prompt":[ids],"n_gen":N,"eos":E}
import os, sys, struct, json, time, select
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from c7x_dev import engine_dev
DEV=engine_dev()   # llm.engine endpoint of core $C7X_CORE (default 0 = c71_0)
PRM=416
def call(fd, cmd, prm_words, timeout=120):
    body=struct.pack('<%dI'%len(prm_words),*prm_words).ljust(PRM,b'\0')
    msg=b'llm.engine'.ljust(64,b'\0')+struct.pack('<IIIi',cmd,0,PRM,0)+body
    os.write(fd,msg)
    r,_,_=select.select([fd],[],[],timeout)
    if not r: raise SystemExit(json.dumps({'error':'rpmsg timeout'}))
    d=os.read(fd,1024)
    cmd_,flags,sz,status=struct.unpack('<IIIi',d[64:80])
    return status, list(struct.unpack('<%dI'%(PRM//4),d[80:80+PRM]))
req=json.loads(sys.argv[1]); fd=os.open(DEV,os.O_RDWR)
t0=time.time()
if not req.get('keep'):
    st,_=call(fd,0,[0]); assert st==0,st
ids=req['prompt']
for i in range(0,len(ids),100):
    ch=ids[i:i+100]; st,r=call(fd,1,[len(ch)]+ch); assert st==0 and r[0]==len(ch),(st,r[0])
n=req.get('n_gen',16); eos=req.get('eos',151643); out=[]; cyc=0
while len(out)<n:
    st,r=call(fd,2,[min(100,n-len(out)),eos]); assert st==0,st
    k=r[0]; out+=r[1:1+k]; cyc+=r[PRM//4-1]
    if k==0 or (k and out[-1]==eos): break
print(json.dumps({'status':2,'tokens':out,'wall_s':round(time.time()-t0,2),'last_call_kcyc':cyc,'via':'rpmsg'}))
