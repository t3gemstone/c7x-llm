#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# usage (board, root): python3 client.py '<json {"prompt":[ids],"n_gen":N,"eos":151643}>'
import mmap, os, sys, struct, time, json
BASE=0x8A0000000+0x80000
req=json.loads(sys.argv[1])
fd=os.open('/dev/mem', os.O_RDWR|os.O_SYNC)
m=mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ|mmap.PROT_WRITE, offset=BASE)
def rd(i): return struct.unpack('<I',m[i*4:i*4+4])[0]
def wr(i,v): m[i*4:i*4+4]=struct.pack('<I',v&0xFFFFFFFF)
alive0=rd(9); time.sleep(0.3)
if rd(9)==alive0: print(json.dumps({'error':'engine not running (alive counter static)'})); sys.exit(2)
p=req['prompt']; wr(2,len(p)); wr(3,req.get('n_gen',16)); wr(8,req.get('eos',151643))
for i,t in enumerate(p): wr(16+i,t)
seq=(rd(0)+1)&0xFFFFFFFF; wr(4,1); wr(0,seq)
t0=time.time()
while rd(1)!=seq:
    if time.time()-t0>req.get('timeout',600): print(json.dumps({'error':'timeout'})); sys.exit(3)
    time.sleep(0.05)
n=rd(5); out=[rd(1100+i) for i in range(n)]
print(json.dumps({'status':rd(4),'tokens':out,'prefill_kcyc':rd(6),'decode_kcyc':rd(7),'wall_s':round(time.time()-t0,2)}))
