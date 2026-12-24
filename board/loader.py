#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# usage (board, root): python3 loader.py <total_bytes> <file>
import mmap, os, sys, struct, time
BASE=0x8A0000000; total=int(sys.argv[1])
# refuse to write past the reserved weight window (the rest of that range is Linux RAM)
size=0
for line in open('/proc/iomem'):
    r,_,name=line.strip().partition(' : ')
    a,b=(int(x,16) for x in r.split('-'))
    if a==BASE and name=='reserved': size=b-a+1
if size==0: sys.exit('no reserved region at 0x%x in /proc/iomem (is the EdgeAI overlay loaded?)'%BASE)
if total>size: sys.exit('model needs %d MB but the reserved window is %d MB: enlarge it first (task board:overlay SIZE=1024 or 1536)'%(total>>20,size>>20))
fd=os.open('/dev/mem', os.O_RDWR|os.O_SYNC)
m=mmap.mmap(fd, (total+0xFFF)&~0xFFF, mmap.MAP_SHARED, mmap.PROT_READ|mmap.PROT_WRITE, offset=BASE)
inp=open(sys.argv[2],'rb'); pos=0; hdr=b''; t0=time.time()
while pos<total:
    d=inp.read(min(8<<20,total-pos))
    if not d: break
    if pos==0: hdr=d[:4096]; m[4096:len(d)]=d[4096:]    # header block last
    else: m[pos:pos+len(d)]=d
    pos+=len(d)
if pos!=total: print('short read',pos,total); sys.exit(1)
m[0:4096]=hdr
print('loaded %d MB in %.1fs'%(total>>20,time.time()-t0), 'magic %x'%struct.unpack('<I',m[0:4])[0])
