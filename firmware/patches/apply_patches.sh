#!/bin/bash
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
# usage: apply_patches.sh <SDK dir> [c7x_1|c7x_2|all]      (default: all)
# SDK dir: ti-processor-sdk-rtos-j722s-evm-11_00_00_06 (recommended) or ti-firmware-builder-j722s-evm-11_00_00_06 (both tested on the board),
#          ti-processor-sdk-rtos-j722s-evm-11_02_02_04 (builds; see docs/SETUP.md).
# Adds llm_engine.c to the vision_apps firmware of C7x_1 (core c71_0) and/or C7x_2 (core c71_1):
#   main.c       declare and call llmEngineStart() right before the FreeRTOS scheduler starts
#   concerto     MMALIB include directories
#   MMU table    one more region: weight window vaddr 0x120000000 -> phys 0x8A0000000, 1.5 GB, non-cacheable (MAIR4)
#                (older trees patched with the 1 GB window are updated in place)
# The SDK itself is NOT part of this repository: download it from TI and accept its license. Running it twice is safe.
set -e
SDK=${1:?path to the TI SDK directory (the one that contains vision_apps/)}; WHICH=${2:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
[ "$WHICH" = all ] && CORES="c7x_1 c7x_2" || CORES=$WHICH

for C in $CORES; do
    DST=$SDK/vision_apps/platform/j722s/rtos/$C
    [ -d "$DST" ] || { echo "not found: $DST"; exit 1; }
    M=$DST/main.c; K=$DST/concerto_${C}_inc.mak; T=$DST/generated/ti_dpl_config.c

    if ! grep -q 'llmEngineStart' "$M"; then
        grep -q '^extern void vTaskStartScheduler( void );' "$M" && grep -q '^    vTaskStartScheduler();' "$M" || { echo "$M: anchor lines not found, patch by hand"; exit 1; }
        sed -i 's|^extern void vTaskStartScheduler( void );|&\nextern void llmEngineStart(void);|; s|^    vTaskStartScheduler();|    llmEngineStart();\n&|' "$M"
    fi

    if ! grep -q 'LLM engine (llm_engine.c)' "$K"; then
        printf '\n# LLM engine (llm_engine.c): MMALIB headers\nIDIRS+=$(MMALIB_PATH)/ti/mmalib\nIDIRS+=$(MMALIB_PATH)/ti/mmalib/src\nIDIRS+=$(MMALIB_PATH)\n' >> "$K"
    fi

    if ! grep -q '0x8A0000000u' "$T"; then
        N=$(sed -n 's/^#define CONFIG_MMU_NUM_REGIONS  (\([0-9]*\)u)/\1/p' "$T")
        [ -n "$N" ] || { echo "$T: CONFIG_MMU_NUM_REGIONS not found"; exit 1; }
        sed -i "s/^#define CONFIG_MMU_NUM_REGIONS  (${N}u)/#define CONFIG_MMU_NUM_REGIONS  ($((N + 1))u)/" "$T"
        # append the region as the last entry of gMmuRegionConfig[] (before its closing "};")
        awk '
            /^MmuP_RegionConfig gMmuRegionConfig\[/ { inside = 1 }
            inside && /^};/ {
                print "    {   /* LLM weights window: phys 0x8A0000000 (1.5 GB, up to the end of DDR), non-cacheable, written by the A53 via /dev/mem */"
                print "        .vaddr = 0x120000000u,"
                print "        .paddr = 0x8A0000000u,"
                print "        .size = 0x60000000u,"
                print "        .attr = {"
                print "            .accessPerm = MMUP_ACCESS_PERM_PRIV_RW_USER_NONE,"
                print "            .privExecute = 1,"
                print "            .userExecute = 0,"
                print "            .shareable = MMUP_SHARABLE_OUTER,"
                print "            .attrIndx = MMUP_ATTRINDX_MAIR4,"
                print "            .global = 1"
                print "        }"
                print "    },"
                inside = 0
            }
            { print }' "$T" > "$T.tmp" && mv "$T.tmp" "$T"
    fi
    # 1 GB window from an earlier version of this script -> 1.5 GB
    sed -i '/\.paddr = 0x8A0000000u,/{n;s/\.size = 0x40000000u,/.size = 0x60000000u,/}; s|phys 0x8A0000000 (1 GB), non-cacheable|phys 0x8A0000000 (1.5 GB, up to the end of DDR), non-cacheable|' "$T"

    cp "$HERE/../llm_engine.c" "$DST/llm_engine.c"
    [ "$(grep -c llmEngineStart "$M")" = 2 ] && grep -A1 '0x8A0000000u' "$T" | grep -q '0x60000000u' && grep -q 'LLM engine (llm_engine.c)' "$K" && echo "done: $DST"
done
