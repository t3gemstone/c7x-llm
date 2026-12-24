# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Byte-level BPE tokenizer for Hugging Face tokenizer.json files of the Qwen2 family, in plain Python (standard library
only: the board has no 'tokenizers' or 'regex' module). It reproduces the Qwen2 pre-tokenizer regex
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
with a hand-written scanner (unicodedata categories for \\p{L}/\\p{N}), NFC normalization, the added (special) tokens,
the GPT-2 byte-to-unicode mapping and the BPE merges. Checked against the 'tokenizers' library: host/tools/check_bpe.py."""
import json, unicodedata

QWEN2_PATTERN = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
                 "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")


def _bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {u: b for b, u in _B2U.items()}


def _cat(c):
    k = unicodedata.category(c)[0]
    return k if k in 'LN' else ''


def _is_l(c): return unicodedata.category(c)[0] == 'L'
def _is_n(c): return unicodedata.category(c)[0] == 'N'
def _is_s(c): return c.isspace()


def pretokenize(s):
    """split s like the Qwen2 regex (leftmost alternative that matches at each position)"""
    out = []; i = 0; n = len(s)
    while i < n:
        c = s[i]
        # 1. contractions, case-insensitive
        if c == "'" and i + 1 < n:
            m = 0
            for suf in ("s", "t", "re", "ve", "m", "ll", "d"):
                if s[i + 1:i + 1 + len(suf)].lower() == suf:
                    m = 1 + len(suf); break
            if m:
                out.append(s[i:i + m]); i += m; continue
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        j = i
        if c not in '\r\n' and not _is_l(c) and not _is_n(c) and i + 1 < n and _is_l(s[i + 1]):
            j = i + 1
        if _is_l(s[j]):
            k = j
            while k < n and _is_l(s[k]): k += 1
            out.append(s[i:k]); i = k; continue
        # 3. \p{N}
        if _is_n(c):
            out.append(c); i += 1; continue
        # 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        j = i + 1 if (c == ' ' and i + 1 < n) else i
        def punct(x): return not _is_s(x) and not _is_l(x) and not _is_n(x)
        if punct(s[j]):
            k = j
            while k < n and punct(s[k]): k += 1
            while k < n and s[k] in '\r\n': k += 1
            out.append(s[i:k]); i = k; continue
        # whitespace alternatives (c is whitespace here)
        k = i
        while k < n and _is_s(s[k]): k += 1
        # 5. \s*[\r\n]+  -> up to the last newline of the whitespace run
        last_nl = -1
        for t in range(i, k):
            if s[t] in '\r\n': last_nl = t
        if last_nl >= 0:
            out.append(s[i:last_nl + 1]); i = last_nl + 1; continue
        # 6. \s+(?!\S)  -> the whole run at the end of the text, else all but its last character
        if k == n:
            out.append(s[i:k]); i = k; continue
        if k - 1 > i:
            out.append(s[i:k - 1]); i = k - 1; continue
        # 7. \s+
        out.append(s[i:k]); i = k
    return out


class Tokenizer:
    def __init__(self, path):
        t = json.load(open(path, encoding='utf-8'))
        m = t['model']
        if m.get('type') != 'BPE':
            raise ValueError('only BPE tokenizers are supported')
        pt = json.dumps(t.get('pre_tokenizer'))
        if json.dumps(QWEN2_PATTERN)[1:-1] not in pt:
            raise ValueError('pre-tokenizer is not the Qwen2 one: %s' % pt[:200])
        self.nfc = (t.get('normalizer') or {}).get('type') == 'NFC'
        self.vocab = m['vocab']
        merges = m['merges']
        self.ranks = {}
        for r, x in enumerate(merges):
            a, b = (x.split(' ', 1) if isinstance(x, str) else x)
            self.ranks[(a, b)] = r
        self.added = {a['content']: a['id'] for a in t.get('added_tokens', [])}
        self.id2tok = {i: s for s, i in self.vocab.items()}
        self.id2tok.update({i: s for s, i in self.added.items()})
        self.special_ids = {a['id'] for a in t.get('added_tokens', []) if a.get('special')}
        self._cache = {}
        self._added_sorted = sorted(self.added, key=len, reverse=True)
        self._added_first = {a[0] for a in self.added if a}

    def _bpe(self, word):
        if word in self._cache:
            return self._cache[word]
        parts = list(word)
        while len(parts) > 1:
            best = None; br = None
            for k in range(len(parts) - 1):
                r = self.ranks.get((parts[k], parts[k + 1]))
                if r is not None and (br is None or r < br):
                    br = r; best = k
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        ids = [self.vocab[p] for p in parts]
        if len(self._cache) < 100000:
            self._cache[word] = ids
        return ids

    def _split_added(self, text):
        """[(segment, is_added)] with the added tokens matched literally, longest first"""
        out = []; i = 0; start = 0; n = len(text)
        while i < n:
            hit = None
            if text[i] in self._added_first:
                for a in self._added_sorted:
                    if text.startswith(a, i):
                        hit = a; break
            if hit:
                if start < i: out.append((text[start:i], False))
                out.append((hit, True)); i += len(hit); start = i
            else:
                i += 1
        if start < n: out.append((text[start:], False))
        return out

    def encode(self, text):
        ids = []
        for seg, is_added in self._split_added(text):
            if is_added:
                ids.append(self.added[seg]); continue
            if self.nfc:
                seg = unicodedata.normalize('NFC', seg)
            for w in pretokenize(seg):
                ids += self._bpe(''.join(_B2U[b] for b in w.encode('utf-8')))
        return ids

    def decode(self, ids, skip_special=True):
        out = []; buf = bytearray()
        for i in ids:
            s = self.id2tok.get(i, '')
            if i in self.added and i not in self.vocab:
                if buf: out.append(buf.decode('utf-8', 'replace')); buf = bytearray()
                if not (skip_special and i in self.special_ids): out.append(s)
                continue
            buf += bytes(_U2B[ch] for ch in s if ch in _U2B)
        if buf: out.append(buf.decode('utf-8', 'replace'))
        return ''.join(out)
