#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""c7x-llm: download language models and run them on the C7x cores of the T3 Gemstone O1 (package t3-c7x-llm-firmware).

  c7x-llm list                   models on the server (* = downloaded, L = loaded)
  c7x-llm pull <model>           download a model to /var/lib/c7x-llm/models (sizes and sha256 are checked)
  c7x-llm run <model> [prompt]   chat with a model; downloads and loads it first if needed. With a prompt (or text on
                                 standard input): one answer, then exit
  c7x-llm run <path> [prompt]    the same with a model on the board: a blob (e.g. qwen2.5-0.5b-instruct_c7x.bin of a release,
                                 with qwen2.5-0.5b-instruct_tokenizer.json or tokenizer.json next to it, or --tokenizer) or a
                                 directory with model_c7x.bin and tokenizer.json (e.g. a Hugging Face directory after
                                 task host:pack-qwen)
  c7x-llm load <model|path>      load a model into the weights window (both C7x cores use it)
  c7x-llm status                 C7x cores, weights window, loaded and downloaded models
  c7x-llm rm <model>             delete a downloaded model
  c7x-llm window <MB>            size of the weights window: 512 (default), 1024 or 1536 MB; needs a reboot

Model server: --url or $C7X_LLM_MODELS_URL (default https://packages.t3gemstone.org/llm-models/); a local directory with the
same layout works too (e.g. a USB stick). Core: --core or $C7X_CORE (0 = c71_0, 1 = c71_1; default: the first free core).
The commands run themselves through sudo (they use /dev/mem, /dev/rpmsg* and /var/lib/c7x-llm)."""
import sys
sys.dont_write_bytecode = True           # nothing is written under /usr/lib/c7x-llm (it belongs to the package)
import os, re, json, glob, time, mmap, fcntl, shutil, signal, struct, select, hashlib, argparse
import urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import bpe

VERSION = '@PKG_VERSION@'
if VERSION.startswith('@'): VERSION = 'dev'
DEFAULT_URL = 'https://packages.t3gemstone.org/llm-models/'
HOME = os.environ.get('C7X_LLM_HOME', '/var/lib/c7x-llm'); STORE = HOME + '/models'
RUN_DIR = '/run/c7x-llm'
WIN_BASE = 0x8A0000000                   # weights window (reserved memory of the Edge AI overlay), read by both C7x cores
BLOB_VERSIONS = (2,)                     # blob header versions this firmware reads (firmware/llm_engine.c)
CORES = {0: '7e000000.dsp', 1: '7e200000.dsp'}
CORE_NAMES = {0: 'c71_0', 1: 'c71_1'}
PKG_LIB = '/usr/lib/t3-c7x-llm-firmware'; BOOT_OVL = '/boot/overlays'; UENV = '/boot/uEnv.txt'
WINDOWS = {512: None, 1024: 'k3-am67a-t3-gem-o1-c7x-llm-window-1g', 1536: 'k3-am67a-t3-gem-o1-c7x-llm-window-1536m'}
NAME_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$'); FILE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
PRM = 416                                # RPMsg parameter block of the llm.engine remote service
STEP = 4                                 # tokens per generate call (the answer is printed as it comes)


class Error(Exception):
    pass


def die(msg):
    print('c7x-llm: ' + str(msg), file=sys.stderr); sys.exit(1)


def warn(msg):
    print('c7x-llm: warning: ' + msg, file=sys.stderr)


def need_root():
    """run this command again through sudo (keeps the c7x-llm environment variables)"""
    if os.geteuid() == 0: return
    if not shutil.which('sudo'): die('this command needs root')
    env = ['%s=%s' % (k, os.environ[k]) for k in ('C7X_LLM_MODELS_URL', 'C7X_CORE', 'C7X_LLM_HOME') if k in os.environ]
    sys.stdout.flush()
    os.execvp('sudo', ['sudo', '--'] + (['env'] + env if env else []) + [sys.executable, os.path.realpath(__file__)] + sys.argv[1:])


def human(n):
    return '%.0f MB' % (n / 1e6) if n < 1e9 else '%.2f GB' % (n / 1e9)


# ---------------------------------------------------------------- model server and local store

def base_url(a):
    u = getattr(a, 'url', None) or os.environ.get('C7X_LLM_MODELS_URL') or DEFAULT_URL
    if '://' not in u: u = 'file://' + os.path.abspath(u)
    return u.rstrip('/') + '/'


def urlopen(url, headers=None, timeout=30):
    return urllib.request.urlopen(urllib.request.Request(url, headers=dict({'User-Agent': 'c7x-llm/' + VERSION}, **(headers or {}))), timeout=timeout)


def valid_entry(m):
    if not (isinstance(m, dict) and isinstance(m.get('name'), str) and NAME_RE.match(m['name']) and isinstance(m.get('files'), dict)):
        return False
    if 'model_c7x.bin' not in m['files'] or 'tokenizer.json' not in m['files'] or m.get('type', 'chat') not in ('chat', 'text'):
        return False
    return all(FILE_RE.match(f) and isinstance(v, dict) and isinstance(v.get('size'), int) and v['size'] >= 0 and
               re.match(r'^[0-9a-f]{64}$', str(v.get('sha256', ''))) for f, v in m['files'].items())


def get_index(a):
    u = base_url(a) + 'index.json'
    try:
        with urlopen(u) as r: d = json.loads(r.read().decode('utf-8'))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise Error('cannot read the model list %s: %s' % (u, getattr(e, 'reason', e)))
    if not isinstance(d, dict) or d.get('format') != 1:
        raise Error('%s: unsupported index format %r (a newer t3-c7x-llm-firmware may be needed)' % (u, d.get('format') if isinstance(d, dict) else d))
    models = {}
    for m in d.get('models', []):
        if valid_entry(m): models[m['name']] = m
        else: warn('%s: skipping an invalid entry: %.100s' % (u, json.dumps(m)))
    return models


def installed():
    out = {}
    for f in sorted(glob.glob(STORE + '/*/manifest.json')):
        try:
            m = json.load(open(f))
            if valid_entry(m) and m['name'] == os.path.basename(os.path.dirname(f)): out[m['name']] = m
        except (OSError, ValueError):
            pass
    return out


def model_dir(name):
    return os.path.join(STORE, name)


def sha256_file(path, h=None, limit=None):
    h = h or hashlib.sha256()
    with open(path, 'rb') as f:
        left = limit
        while True:
            d = f.read(8 << 20 if left is None else min(8 << 20, left))
            if not d: break
            h.update(d)
            if left is not None: left -= len(d)
    return h


class Progress:
    def __init__(self, label, total):
        self.label, self.total, self.t0, self.last, self.tty = label, total, time.time(), 0, sys.stderr.isatty()

    def show(self, done, first=0, end=False):
        now = time.time()
        if not end and now - self.last < 0.5: return
        self.last = now; rate = (done - first) / max(now - self.t0, 1e-3)
        line = '  %-24s %s / %s  %5.1f MB/s' % (self.label, human(done), human(self.total), rate / 1e6)
        if self.tty: print('\r' + line + ('\n' if end else ''), end='', file=sys.stderr, flush=True)
        elif end: print(line, file=sys.stderr)


def download(url, path, size, sha):
    part = path + '.part'; have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size: os.remove(part); have = 0
    h = sha256_file(part) if have else hashlib.sha256()
    for attempt in range(5):
        try:
            hdr = {'Range': 'bytes=%d-' % have} if 0 < have < size else {}
            if have == size: break
            with urlopen(url, hdr, timeout=60) as r:
                if have and getattr(r, 'status', None) != 206:          # the server sent the whole file again
                    have = 0; h = hashlib.sha256()
                p = Progress(os.path.basename(path), size); first = have
                with open(part, 'ab' if have else 'wb') as f:
                    while True:
                        d = r.read(1 << 20)
                        if not d: break
                        if have + len(d) > size: raise Error('%s is larger than the index says (%d bytes)' % (url, size))
                        f.write(d); h.update(d); have += len(d); p.show(have, first)
                p.show(have, first, end=True)
            if have == size: break
        except (urllib.error.URLError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404): raise Error('%s: %s' % (url, e))
            warn('%s: %s, retrying' % (url, getattr(e, 'reason', e))); time.sleep(3 * (attempt + 1))
    if have != size: raise Error('%s: got %d of %d bytes' % (url, have, size))
    if h.hexdigest() != sha:
        os.remove(part); raise Error('%s: sha256 mismatch (file removed, run the command again)' % url)
    os.replace(part, path)


def blob_header(path_or_bytes):
    d = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, 'rb').read(64)
    magic, ver, nl, dim = struct.unpack('<4I', bytes(d[:16]))
    return magic == 0x4C4C4D31, ver, nl, dim


def check_blob(p):
    try: ok, ver, _, _ = blob_header(p)
    except (OSError, struct.error): raise Error('%s: cannot read a model header' % p)
    if not ok: raise Error('%s is not a c7x-llm model (no LLM1 header; pack it with task host:pack-qwen)' % p)
    if ver not in BLOB_VERSIONS: raise Error('%s: model format %d is not supported by this firmware (update t3-c7x-llm-firmware)' % (p, ver))


def pull(a, name, models=None):
    models = models if models is not None else get_index(a)
    if name not in models:
        raise Error('no model %r on %s (see: c7x-llm list)' % (name, base_url(a)))
    m = models[name]; d = model_dir(name); old = installed().get(name)
    def have(f, v):                       # unchanged since the last download (same sha256 in the manifest, same size)
        p = os.path.join(d, f)
        return bool(old) and old['files'].get(f) == v and os.path.isfile(p) and os.path.getsize(p) == v['size']
    todo = [(f, v) for f, v in sorted(m['files'].items(), key=lambda x: x[1]['size']) if not have(f, v)]
    if not todo and old == m:
        print('%s: already downloaded (%s)' % (name, d)); return m
    os.makedirs(d, exist_ok=True)
    need = sum(v['size'] - (os.path.getsize(os.path.join(d, f + '.part')) if os.path.exists(os.path.join(d, f + '.part')) else 0) for f, v in todo)
    free = shutil.disk_usage(d).free
    if need > free - (200 << 20): raise Error('%s needs %s of disk space, %s is free in %s' % (name, human(need), human(free), d))
    print('%s: downloading %s from %s' % (name, human(need), base_url(a)))
    if os.path.exists(d + '/manifest.json'): os.remove(d + '/manifest.json')
    for f, v in todo:
        download(base_url(a) + name + '/' + f, os.path.join(d, f), v['size'], v['sha256'])
    ok, ver, _, _ = blob_header(d + '/model_c7x.bin')
    if not ok or ver not in BLOB_VERSIONS:
        raise Error('%s: model format %s is not supported by this firmware (update t3-c7x-llm-firmware)' % (name, ver if ok else '?'))
    for f in os.listdir(d):
        if f not in m['files'] and f != 'manifest.json': os.remove(os.path.join(d, f))
    with open(d + '/manifest.json.tmp', 'w') as f: json.dump(m, f, indent=1)
    os.replace(d + '/manifest.json.tmp', d + '/manifest.json')
    print('%s: ready (%s)' % (name, d))
    return m


# ---------------------------------------------------------------- C7x cores, weights window

def remoteprocs():
    """{core: /sys/class/remoteproc/remoteprocN}"""
    out = {}
    for r in glob.glob('/sys/class/remoteproc/remoteproc*'):
        try: n = open(r + '/name').read().strip()
        except OSError: continue
        for c, name in CORES.items():
            if n == name: out[c] = r
    return out


def engine_devs():
    """{core: /dev/rpmsgN} of the llm.engine endpoint (port 21) of each C7x core"""
    out = {}
    for d in glob.glob('/sys/class/rpmsg/rpmsg[0-9]*'):
        p = os.path.realpath(d + '/device')
        for c, name in CORES.items():
            if p.endswith('.21') and ('/' + name + '/') in p + '/': out[c] = '/dev/' + os.path.basename(d)
    return out


def trace_info(core):
    """(context length, 'weights found' line) from the trace of the core (debugfs), or (None, None)"""
    r = remoteprocs().get(core)
    if not r: return None, None
    try: t = open('/sys/kernel/debug/remoteproc/%s/trace0' % os.path.basename(r), 'rb').read().replace(b'\0', b'').decode('ascii', 'replace')
    except OSError: return None, None
    lines = [l for l in t.splitlines() if 'eng: weights found' in l or 'eng: unsupported model' in l]
    if not lines: return None, None
    m = re.search(r'context (\d+)', lines[-1])
    return (int(m.group(1)) if m else None), lines[-1].strip()


def window_size():
    """bytes of the reserved weights window at 0x8A0000000 (0 if Linux does not reserve it)"""
    for line in open('/proc/iomem'):
        r, _, name = line.strip().partition(' : ')
        try: lo, hi = (int(x, 16) for x in r.split('-'))
        except ValueError: continue
        if lo == WIN_BASE and name == 'reserved': return hi - lo + 1
    return 0


def map_window(size, write=False):
    fd = os.open('/dev/mem', (os.O_RDWR if write else os.O_RDONLY) | os.O_SYNC)
    try:
        return mmap.mmap(fd, (size + 0xFFF) & ~0xFFF, mmap.MAP_SHARED, mmap.PROT_READ | (mmap.PROT_WRITE if write else 0), offset=WIN_BASE)
    finally:
        os.close(fd)


def samples(size):
    """offsets compared to tell which model is in the window (header + 16 blocks spread over the blob)"""
    return [0] + [((size * i // 17) & ~0xFFF) for i in range(1, 17)]


def known_blobs():
    """{label: blob} of the downloaded models and of the model file loaded last (c7x-llm load/run <path>)"""
    out = {n: model_dir(n) + '/model_c7x.bin' for n in installed()}
    try:
        d = json.load(open(HOME + '/loaded.json'))
        if os.path.isfile(d['blob']) and d['blob'] not in out.values(): out[d['label']] = d['blob']
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return out


def loaded_model(blobs=None):
    """label of the model (from {label: blob path}, default known_blobs()) that is in the weights window, or None"""
    w = window_size()
    if not w: return None
    blobs = known_blobs() if blobs is None else blobs
    blobs = {n: p for n, p in blobs.items() if os.path.isfile(p)}
    try: mm = map_window(min(w, max([os.path.getsize(p) for p in blobs.values()] or [4096])))
    except (OSError, ValueError): return None
    try:
        for n, p in blobs.items():
            size = os.path.getsize(p)
            if size > w: continue
            with open(p, 'rb') as f:
                same = True
                for off in samples(size):
                    f.seek(off); d = f.read(4096)
                    if mm[off:off + len(d)] != d: same = False; break
            if same: return n
    finally:
        mm.close()
    return None


def lock_core(core, wait=False):
    os.makedirs(RUN_DIR, exist_ok=True)
    fd = os.open('%s/core%d.lock' % (RUN_DIR, core), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        os.close(fd); return None
    os.ftruncate(fd, 0); os.write(fd, b'%d\n' % os.getpid())
    return fd


def unlock(fd):
    if fd is not None: os.close(fd)


def core_busy(core):
    """pid of the c7x-llm process that uses the core (0: free), without taking the lock"""
    try: fd = os.open('%s/core%d.lock' % (RUN_DIR, core), os.O_RDONLY)
    except OSError: return 0
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB); return 0
    except BlockingIOError:
        return lock_holder(core) or -1
    finally:
        os.close(fd)


def lock_holder(core):
    try: return int(open('%s/core%d.lock' % (RUN_DIR, core)).read().strip() or 0)
    except (OSError, ValueError): return 0


class Engine:
    """client of the llm.engine RPMsg service of one C7x core (firmware/llm_engine.c)"""
    def __init__(self, core, dev):
        self.core, self.fd = core, os.open(dev, os.O_RDWR)

    def call(self, cmd, words, timeout=120):
        body = struct.pack('<%dI' % len(words), *words).ljust(PRM, b'\0')
        os.write(self.fd, b'llm.engine'.ljust(64, b'\0') + struct.pack('<IIIi', cmd, 0, PRM, 0) + body)
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r: raise Error('C7x core %d did not answer in %d s' % (self.core, timeout))
        d = os.read(self.fd, 1024); st = struct.unpack('<i', d[76:80])[0]
        if st != 0: raise Error('C7x core %d: request %d failed (status %d)' % (self.core, cmd, st))
        return struct.unpack('<%dI' % (PRM // 4), d[80:80 + PRM])

    def reset(self): self.call(0, [0])

    def feed(self, ids):
        for i in range(0, len(ids), 100):
            ch = ids[i:i + 100]; r = self.call(1, [len(ch)] + ch)
            if r[0] != len(ch): raise Error('C7x core %d took %d of %d tokens' % (self.core, r[0], len(ch)))

    def generate(self, n, eos):
        r = self.call(2, [n, eos]); return list(r[1:1 + r[0]])

    def rescan(self): self.call(9, [], timeout=60)

    def close(self): os.close(self.fd)


def load(name, p):
    """copy a model blob into the weights window and make both engines read it (name: for the messages)"""
    check_blob(p); size = os.path.getsize(p)
    w = window_size(); need = (size + (1 << 20) - 1) >> 20
    if not w: raise Error('no weights window at 0x8a0000000 in /proc/iomem: is the c7x-llm firmware running (reboot after installing the package)?')
    if need > w >> 20:
        fit = min(x for x in WINDOWS if x >= need) if need <= max(WINDOWS) else None
        raise Error('%s needs a %d MB weights window, it is %d MB now%s' % (name, need, w >> 20,
                    ': run "sudo c7x-llm window %d" and reboot' % fit if fit else ' (the largest is %d MB)' % max(WINDOWS)))
    devs = engine_devs()
    if not devs: raise Error('no C7x core runs the LLM engine: is t3-c7x-llm-firmware installed and the board rebooted?')
    locks = {c: lock_core(c) for c in devs}
    busy = [c for c, l in locks.items() if l is None]
    try:
        if busy:
            raise Error('C7x core %s is in use (c7x-llm run, pid %s): a model can be loaded only while no core is in use' %
                        (busy[0], lock_holder(busy[0]) or '?'))
        mm = map_window(size, write=True); t0 = time.time(); pr = Progress('-> weights window', size)
        try:
            mm[0:4] = b'\0\0\0\0'                     # no valid header while the window is rewritten
            with open(p, 'rb') as f:
                hdr = f.read(4096); pos = len(hdr)
                while pos < size:
                    d = f.read(min(8 << 20, size - pos))
                    if not d: raise Error('%s: short read' % p)
                    mm[pos:pos + len(d)] = d; pos += len(d); pr.show(pos)
                mm[0:len(hdr)] = hdr                  # header last
            pr.show(size, end=True)
        finally:
            mm.close()
        for c, dev in sorted(devs.items()):
            e = Engine(c, dev)
            try: e.rescan()
            finally: e.close()
        ctx, line = trace_info(min(devs))
        if line and 'unsupported' in line: raise Error('the engine does not accept %s: %s' % (name, line))
        print('%s: loaded in %.1f s (C7x core%s %s%s)' % (name, time.time() - t0, 's' if len(devs) > 1 else '',
              ' and '.join(CORE_NAMES[c] for c in sorted(devs)), ', context %d tokens' % ctx if ctx else ''))
        if not p.startswith(STORE + '/'):                # remembered so that status and list can name it
            os.makedirs(HOME, exist_ok=True)
            with open(HOME + '/loaded.json.tmp', 'w') as f: json.dump({'label': p, 'blob': p}, f)
            os.replace(HOME + '/loaded.json.tmp', HOME + '/loaded.json')
    finally:
        for l in locks.values(): unlock(l)


# ---------------------------------------------------------------- generation

class Stop:
    """Ctrl-C ends the answer between two engine calls instead of cutting a request in half"""
    def __enter__(self):
        self.hit = False; self.old = signal.signal(signal.SIGINT, self._h); return self

    def _h(self, *_): self.hit = True

    def __exit__(self, *_): signal.signal(signal.SIGINT, self.old)


def generate(eng, tok, n_max, eos, out, stop):
    """greedy decoding, printed as it comes; returns (tokens without the stop token, ended with eos[0], seconds)"""
    toks, shown, t0, clean = [], '', time.time(), False
    while len(toks) < n_max and not stop.hit:
        new = eng.generate(min(STEP, n_max - len(toks)), eos[0])
        if not new: break
        end = next((i for i, t in enumerate(new) if t in eos), None)
        if end is not None:
            clean = new[end] == eos[0] and end == len(new) - 1; toks += new[:end]
        else:
            toks += new
        text = tok.decode(toks)
        if end is None: text = text.rstrip('\ufffd')          # an incomplete UTF-8 character waits for the next token
        out(text[len(shown):]); shown = text
        if end is not None: break
    return toks, clean, time.time() - t0


def stats(n, sec):
    return '[%d tokens, %.1f tokens/s]' % (n, n / sec if sec > 0 else 0)


class Chat:
    """ChatML conversation; the KV cache stays on the C7x between turns, the oldest turns are dropped when the context is full"""
    def __init__(self, eng, tok, system, ctx, max_new, eos):
        self.eng, self.tok, self.system, self.ctx, self.max_new, self.eos = eng, tok, system, ctx, max_new, eos
        self.turns, self.synced, self.pos = [], False, 0

    def text(self, turns, q):
        s = '<|im_start|>system\n%s<|im_end|>\n' % self.system if self.system else ''
        s += ''.join('<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n' % t for t in turns)
        return s + '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' % q

    def ask(self, q, out, stop):
        room = min(self.max_new, self.ctx // 4)                     # at least this much room for the answer
        ids = None
        if self.synced:
            ids = self.tok.encode('<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n' % q)
            if self.pos + len(ids) + room > self.ctx: ids = None
        if ids is None:
            dropped = 0
            while True:
                ids = self.tok.encode(self.text(self.turns, q))
                if len(ids) + room <= self.ctx or not self.turns: break
                self.turns.pop(0); dropped += 1
            if len(ids) + 16 > self.ctx: raise Error('the message is too long for the context (%d tokens)' % self.ctx)
            if dropped: print('(context full: the %d oldest turn%s left out)' % (dropped, 's' if dropped > 1 else ''), file=sys.stderr)
            self.eng.reset(); self.pos = 0
        self.synced = False
        self.eng.feed(ids); self.pos += len(ids)
        toks, clean, sec = generate(self.eng, self.tok, min(self.max_new, self.ctx - self.pos - 1), self.eos, out, stop)
        self.pos += len(toks); self.turns.append((q, self.tok.decode(toks).strip()))
        self.synced = clean                                         # a cut answer is fed again from the start next time
        return toks, sec

    def new(self):
        self.turns, self.synced = [], False


def complete(eng, tok, prompt, ctx, max_new, eos, out, stop):
    ids = tok.encode(prompt)
    if len(ids) + 16 > ctx: raise Error('the prompt is too long for the context (%d tokens)' % ctx)
    eng.reset(); eng.feed(ids)
    toks, _, sec = generate(eng, tok, min(max_new, ctx - len(ids) - 1), eos, out, stop)
    return toks, sec


def is_path(arg):
    return '/' in arg or arg.startswith('~') or os.path.exists(arg)


def local_model(a, arg):
    """a model on the board: a blob file, or a directory with model_c7x.bin (or one *_c7x.bin) and tokenizer.json"""
    p = os.path.realpath(os.path.expanduser(arg))
    if os.path.isdir(p):
        d = p; c = [d + '/model_c7x.bin'] if os.path.isfile(d + '/model_c7x.bin') else sorted(glob.glob(d + '/*_c7x.bin'))
        if len(c) != 1: raise Error('%s: expected model_c7x.bin (or one *_c7x.bin) in it, found %s' % (arg, len(c) or 'none'))
        blob = c[0]
    elif os.path.isfile(p):
        blob, d = p, os.path.dirname(p)
    else:
        raise Error('%s: no such file or directory (and not a model name: see c7x-llm list)' % arg)
    check_blob(blob)
    m = {'label': arg, 'blob': blob, 'tokenizer': None, 'type': None, 'system': None, 'eos': None}
    try:                                                   # a model directory of c7x-llm (copied from /var/lib/c7x-llm/models)
        e = json.load(open(d + '/manifest.json'))
        if valid_entry(e): m.update(type=e.get('type', 'chat'), system=e.get('system'), eos=e.get('eos'))
    except (OSError, ValueError):
        pass
    if m['eos'] is None:                                   # a Hugging Face directory
        try:
            g = json.load(open(d + '/generation_config.json')).get('eos_token_id')
            m['eos'] = [g] if isinstance(g, int) else [int(x) for x in g]
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    tp = getattr(a, 'tokenizer', None)
    if tp: m['tokenizer'] = os.path.realpath(os.path.expanduser(tp))
    else:                                                  # <model>_tokenizer.json next to <model>_c7x.bin (release files), else tokenizer.json
        stem = os.path.basename(blob)[:-len('_c7x.bin')] if blob.endswith('_c7x.bin') else None
        c = [d + '/' + stem + '_tokenizer.json'] if stem else []
        m['tokenizer'] = next((x for x in c if os.path.isfile(x)), d + '/tokenizer.json')
    return m


def store_model(a, name):
    m = installed().get(name) or pull(a, name)
    return {'label': name, 'blob': model_dir(name) + '/model_c7x.bin', 'tokenizer': model_dir(name) + '/tokenizer.json',
            'type': m.get('type', 'chat'), 'system': m.get('system', ''), 'eos': m.get('eos')}


def resolve(a, arg):
    return local_model(a, arg) if is_path(arg) else store_model(a, arg)


def finish_model(a, m):
    """tokenizer, model type and stop tokens; --type, --system and --tokenizer take precedence"""
    if not os.path.isfile(m['tokenizer']):
        raise Error('%s: tokenizer not found (%s): put it next to the model (<model>_tokenizer.json of the release, or tokenizer.json) '
                    'or give --tokenizer <tokenizer.json of the original model>' % (m['label'], m['tokenizer']))
    try: tok = bpe.Tokenizer(m['tokenizer'])
    except (ValueError, KeyError) as e: raise Error('%s: unsupported tokenizer: %s' % (m['tokenizer'], e))
    im_end, eot = tok.added.get('<|im_end|>'), tok.added.get('<|endoftext|>')
    eos = [int(x) for x in m['eos']] if m['eos'] else None
    typ = a.type or m['type']
    if not typ:                                            # Instruct models stop at <|im_end|>
        typ = 'chat' if (eos and im_end in eos) or (not eos and re.search(r'instruct|chat', m['blob'].lower())) else 'text'
    if not eos: eos = [x for x in ((im_end, eot) if typ == 'chat' else (eot,)) if x is not None]
    if typ == 'chat' and im_end is None: raise Error('%s: no <|im_end|> token, so no chat format: use --type text' % m['tokenizer'])
    if typ == 'chat' and eos[0] != im_end: eos = [im_end] + [x for x in eos if x != im_end]
    if not eos: raise Error('%s: no stop token (<|endoftext|>) in the tokenizer' % m['tokenizer'])
    system = a.system if a.system is not None else (m['system'] if m['system'] is not None else 'You are a helpful assistant.')
    return tok, typ, system, eos


def pick_core(a, devs):
    want = a.core if a.core is not None else os.environ.get('C7X_CORE', '')
    if want != '':
        try: c = int(want)
        except ValueError: raise Error('core must be 0 (c71_0) or 1 (c71_1), not %r' % want)
        if c not in CORES: raise Error('core must be 0 (c71_0) or 1 (c71_1), not %r' % want)
        if c not in devs: raise Error('C7x core %d (%s) does not run the LLM engine (found: %s)' % (c, CORE_NAMES[c], sorted(devs) or 'none'))
        l = lock_core(c)
        if l is None: raise Error('C7x core %d is in use (pid %s); the other core: --core %d' % (c, lock_holder(c) or '?', 1 - c))
        return c, l
    for c in sorted(devs):
        l = lock_core(c)
        if l is not None: return c, l
    raise Error('both C7x cores are in use (pids %s)' % ', '.join(str(lock_holder(c) or '?') for c in sorted(devs)))


def check_prompt(text):
    # stdin and argv can contain surrogate escapes for incomplete input bytes.
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        raise Error('Invalid UTF-8 input. Set the terminal to UTF-8 and retype the line.') from None
    return text


def read_prompt(label):
    # Linux serial consoles may erase only the last byte of a UTF-8 character.
    import termios
    iutf8 = getattr(termios, 'IUTF8', 0x4000)  # Linux asm-generic/termbits.h
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)
    change = not (original[0] & iutf8)
    if change:
        attrs = original.copy()
        attrs[0] |= iutf8
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    try:
        return check_prompt(input(label))
    finally:
        if change:
            termios.tcsetattr(fd, termios.TCSANOW, original)


def run(a):
    m = resolve(a, a.model)
    tok, typ, system, eos = finish_model(a, m)
    blob = {m['label']: m['blob']}
    devs = engine_devs()
    if not devs: raise Error('no C7x core runs the LLM engine: is t3-c7x-llm-firmware installed and the board rebooted?')
    core, lk = pick_core(a, devs)
    try:
        if loaded_model(blob) != m['label']:
            unlock(lk); lk = None
            load(m['label'], m['blob'])
            core, lk = pick_core(a, engine_devs())
            if loaded_model(blob) != m['label']: raise Error('another model was loaded in the meantime')
        ctx = trace_info(core)[0] or 1024
        eng = Engine(core, devs[core])
        chat = typ == 'chat'
        prompt = ' '.join(a.prompt) if a.prompt else (sys.stdin.read() if not sys.stdin.isatty() else None)
        def out(s): sys.stdout.write(s); sys.stdout.flush()
        c = Chat(eng, tok, system, ctx, a.max_tokens, eos) if chat else None
        if prompt is not None:                                       # one answer
            check_prompt(prompt)
            with Stop() as st:
                toks, sec = c.ask(prompt.strip(), out, st) if chat else complete(eng, tok, prompt, ctx, a.max_tokens, eos, out, st)
            print(flush=True)
            if a.verbose: print(stats(len(toks), sec), file=sys.stderr)
            return
        print('%s on C7x core %d (%s), context %d tokens. Empty line or Ctrl-D: exit; /new: new %s; Ctrl-C stops an answer.' %
              (m['label'] + ('' if chat else ' (text completion)'), core, CORE_NAMES[core], ctx, 'conversation' if chat else 'text'), file=sys.stderr)
        while True:
            try: q = read_prompt('\n> ' if chat else '\ntext> ')
            except (EOFError, KeyboardInterrupt): print(); break
            except Error as e:
                warn(str(e)); continue
            if not q.strip() or q.strip() in ('/exit', '/quit'): break
            if q.strip() == '/new':
                if c: c.new()
                print('(new conversation)', file=sys.stderr); continue
            try:
                with Stop() as st:
                    if chat: toks, sec = c.ask(q.strip(), out, st)
                    else: out(q); toks, sec = complete(eng, tok, q, ctx, a.max_tokens, eos, out, st)
                print(flush=True); print(stats(len(toks), sec) + (' (stopped)' if st.hit else ''), file=sys.stderr)
            except Error as e:
                print(flush=True); warn(str(e))
                if c: c.synced = False
    finally:
        unlock(lk)


# ---------------------------------------------------------------- boot configuration

def overlays_line(text):
    lines = text.split('\n'); idx = [i for i, l in enumerate(lines) if l.startswith('overlays=')]
    return lines, (idx[-1] if idx else None)


def set_window(mb):
    if mb not in WINDOWS: raise Error('the window can be %s MB' % ', '.join(str(x) for x in sorted(WINDOWS)))
    if not os.path.isfile(UENV) or not os.path.isdir(BOOT_OVL): raise Error('%s or %s not found' % (UENV, BOOT_OVL))
    text = open(UENV, newline='').read(); lines, i = overlays_line(text)
    if i is None: raise Error('%s has no overlays= line: install t3-c7x-llm-firmware first' % UENV)
    cr = lines[i].endswith('\r'); ents = lines[i][len('overlays='):].rstrip('\r').split()
    if not any('edgeai-apps' in os.path.basename(e) for e in ents): raise Error('the Edge AI overlay is not in the overlays= line of %s' % UENV)
    old = [e for e in ents if os.path.basename(e).startswith('k3-am67a-t3-gem-o1-c7x-llm-window-')]
    ents = [e for e in ents if e not in old]
    name = WINDOWS[mb]
    if name:
        src = '%s/%s.dtbo' % (PKG_LIB, name)
        if not os.path.isfile(src): raise Error('%s not found (reinstall t3-c7x-llm-firmware)' % src)
        shutil.copyfile(src, '%s/%s.dtbo.tmp' % (BOOT_OVL, name)); os.replace('%s/%s.dtbo.tmp' % (BOOT_OVL, name), '%s/%s.dtbo' % (BOOT_OVL, name))
        ents.append(name + '.dtbo')                    # after the Edge AI overlay, whose carveout it resizes
    for e in old:
        if os.path.basename(e) != (name or '') + '.dtbo':
            try: os.remove(os.path.join(BOOT_OVL, os.path.basename(e)))
            except OSError: pass
    other = [e for e in ents if re.search(r'edgeai-apps-[0-9]+[gm]\.dtbo$', e)]
    if other and not name: warn('%s sets its own window size (task board:overlay)' % other[0])
    lines[i] = 'overlays=' + ' '.join(ents) + ('\r' if cr else '')
    new = '\n'.join(lines)
    if new != text:
        with open(UENV + '.tmp', 'w', newline='') as f: f.write(new)
        os.replace(UENV + '.tmp', UENV); os.sync()
    now = window_size() >> 20
    print('weights window: %d MB after the next reboot (now %d MB); Linux has %d MB %s RAM then.' %
          (mb, now, abs(mb - now), 'less' if mb > now else 'more') if mb != now else 'weights window: %d MB (the current size, no reboot needed)' % mb)
    if mb != now: print('reboot now: sudo reboot')


# ---------------------------------------------------------------- commands

def cmd_list(a):
    loc = installed()
    try: models = get_index(a)
    except Error as e:
        if not loc: raise
        warn(str(e) + '; showing the downloaded models only'); models = loc
    cur = loaded_model({n: model_dir(n) + '/model_c7x.bin' for n in loc})
    w = window_size() >> 20
    print('%-26s %-5s %9s %7s  %s' % ('MODEL', 'TYPE', 'SIZE', 'WINDOW', 'DESCRIPTION'))
    for n, m in sorted(models.items()):
        size = m['files']['model_c7x.bin']['size']; need = (size + (1 << 20) - 1) >> 20
        win = min([x for x in WINDOWS if x >= need] or [0])
        mark = ('*' if n in loc else ' ') + ('L' if n == cur else ' ')
        print('%-26s %-5s %9s %7s  %s' % (mark + n, m.get('type', 'chat'), human(size), ('%d MB' % win) + ('!' if win > w else ' '),
                                          m.get('description', '')))
    print('\n* downloaded  L loaded  ! needs a larger weights window than now (%d MB): c7x-llm window <MB>' % w)


def cmd_status(a):
    rp, devs = remoteprocs(), engine_devs()
    for c in sorted(CORES):
        r = rp.get(c)
        state = open(r + '/state').read().strip() if r else 'not found'
        fw = open(r + '/firmware').read().strip() if r else ''
        who = core_busy(c)
        print('C7x core %d (%s): %s, %s; LLM engine %s%s' % (c, CORE_NAMES[c], state, fw or '?', devs.get(c, 'not found'),
              ', in use (pid %d)' % who if who else ''))
    w = window_size()
    print('weights window: %s' % ('%d MB at 0x%x' % (w >> 20, WIN_BASE) if w else 'not reserved (no Edge AI overlay?)'))
    loc = installed(); cur = loaded_model()
    ctx, line = trace_info(min(devs)) if devs else (None, None)
    print('loaded model: %s%s' % (cur or ('unknown (not loaded with c7x-llm)' if line and 'weights found' in line else 'none'),
                                  ', context %d tokens' % ctx if cur and ctx else ''))
    for n, m in sorted(loc.items()):
        print('downloaded: %-26s %s' % (n, human(sum(v['size'] for v in m['files'].values()))))
    if not loc: print('downloaded: none (c7x-llm list, c7x-llm pull <model>)')


def cmd_rm(a):
    d = model_dir(a.model)
    if not NAME_RE.match(a.model) or not os.path.isdir(d): raise Error('%s is not downloaded' % a.model)
    shutil.rmtree(d); print('%s: removed' % a.model)


def main():
    p = argparse.ArgumentParser(prog='c7x-llm', description=__doc__.split('\n\n')[0],
                                epilog='\n\n'.join(__doc__.split('\n\n')[1:]), formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--version', action='version', version='c7x-llm ' + VERSION)
    sp = p.add_subparsers(dest='cmd', metavar='command')
    u = argparse.ArgumentParser(add_help=False); u.add_argument('--url', help='model server or directory (default: %s)' % DEFAULT_URL)
    sp.add_parser('list', parents=[u], help='models on the server')
    q = sp.add_parser('pull', parents=[u], help='download a model'); q.add_argument('model')
    q = sp.add_parser('run', parents=[u], help='chat with a model (or answer one prompt)')
    q.add_argument('model', help='model name (c7x-llm list) or path of a model file or directory on the board')
    q.add_argument('prompt', nargs='*')
    q.add_argument('--core', help='C7x core: 0 (c71_0) or 1 (c71_1); default: $C7X_CORE or the first free core')
    q.add_argument('--system', help='system prompt (chat models)')
    q.add_argument('--tokenizer', help='tokenizer.json for a model file (default: <model>_tokenizer.json or tokenizer.json next to it)')
    q.add_argument('--type', choices=('chat', 'text'), help='chat (Instruct models) or text completion (base models); default: from the model')
    q.add_argument('--max-tokens', type=int, default=512, help='longest answer in tokens (default 512)')
    q.add_argument('-v', '--verbose', action='store_true', help='print the speed after a one-prompt answer')
    q = sp.add_parser('load', parents=[u], help='load a model into the weights window')
    q.add_argument('model', help='model name or path of a model file or directory')
    sp.add_parser('status', help='cores, weights window, models')
    q = sp.add_parser('rm', help='delete a downloaded model'); q.add_argument('model')
    q = sp.add_parser('window', help='size of the weights window (MB; reboot needed)'); q.add_argument('mb', type=int, choices=sorted(WINDOWS))
    a, rest = p.parse_known_args()
    if a.cmd == 'run' and rest and not any(x.startswith('-') for x in rest): a.prompt += rest    # options before the prompt
    elif rest: p.error('unrecognized arguments: ' + ' '.join(rest))
    if not a.cmd: p.print_help(); return
    need_root()                           # /proc/iomem, /dev/mem, /dev/rpmsg*, /var/lib/c7x-llm
    try:
        if a.cmd == 'list': cmd_list(a)
        elif a.cmd == 'pull': pull(a, a.model)
        elif a.cmd == 'run': run(a)
        elif a.cmd == 'load': m = resolve(a, a.model); load(m['label'], m['blob'])
        elif a.cmd == 'status': cmd_status(a)
        elif a.cmd == 'rm': cmd_rm(a)
        elif a.cmd == 'window': set_window(a.mb)
    except Error as e:
        die(e)
    except KeyboardInterrupt:
        print(file=sys.stderr); sys.exit(130)


if __name__ == '__main__':
    main()
