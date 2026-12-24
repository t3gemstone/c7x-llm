#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Compare the plain-Python tokenizer of the board tool (board/cli/bpe.py) with the 'tokenizers' library.
usage: check_bpe.py <tokenizer.json> [text files...]   (default texts: host/qwen/chunks.json, built-in samples, random strings)"""
import sys, os, json, random, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + '/../../board/cli'); import bpe
from tokenizers import Tokenizer
path = sys.argv[1]; ref = Tokenizer.from_file(path); t0 = time.time(); mine = bpe.Tokenizer(path); print('load %.2fs' % (time.time() - t0))
texts = ["Hello, world!", "The capital of France is", "Türkiye'nin başkenti Ankara'dır. İstanbul'da 15.462.452 kişi yaşıyor.",
         "def f(x):\n\treturn x**2  # kare\n\n\n", "  leading and trailing  ", "\r\n\r\n x \n", "I'M HERE, it's they're we'VE",
         "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nNe haber?<|im_end|>\n<|im_start|>assistant\n",
         "日本語のテキスト、中文文本。한국어 😀👍🏽 e\u0301 ﬁ ½ ٣٤٥", "a\u00a0b\u2003c\u200bd", "1234567890 3.14159", "''' \"\"\" ``` ---", "x" * 300]
for f in sys.argv[2:]: texts.append(open(f, encoding='utf-8').read())
cj = HERE + '/../qwen/chunks.json'
if os.path.exists(cj):
    d = json.load(open(cj)); texts += [ref.decode(c) for c in (d['calib'] + d['test'] if isinstance(d, dict) else d)[:40]]
rnd = random.Random(1); pool = "aAzZçğıİöşüÇĞÖŞÜ0123456789 \t\n\r.,;:'\"!?-_()[]{}<>/\\|@#$%^&*+=~`ñé漢字😀\u00a0\u3000"
texts += [''.join(rnd.choice(pool) for _ in range(rnd.randint(1, 80))) for _ in range(3000)]
bad = 0; t0 = time.time(); ntok = 0
for s in texts:
    a = ref.encode(s, add_special_tokens=False).ids; b = mine.encode(s); ntok += len(b)
    if a != b:
        bad += 1
        if bad <= 5: print('MISMATCH', repr(s[:80]), a[:20], b[:20])
    if mine.decode(b, skip_special=False) != ref.decode(a, skip_special_tokens=False):
        bad += 1
        if bad <= 5: print('DECODE MISMATCH', repr(s[:80]))
print('%d texts, %d tokens, %d mismatches, %.1f s' % (len(texts), ntok, bad, time.time() - t0))
sys.exit(1 if bad else 0)
