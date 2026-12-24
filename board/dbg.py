# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import mmap, os, struct, json, sys
BASE=0x8A0000000+0x80000
fd=os.open('/dev/mem', os.O_RDWR|os.O_SYNC); m=mmap.mmap(fd,0x10000,mmap.MAP_SHARED,mmap.PROT_READ|mmap.PROT_WRITE,offset=BASE)
if sys.argv[1]=='set': m[44:48]=struct.pack('<I',0xD0D0)
else:
    d={}
    for s in range(13): d[s]=list(struct.unpack('<16f',m[(2000+s*16)*4:(2000+s*16+16)*4]))
    print(json.dumps(d))
