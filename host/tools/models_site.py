#!/usr/bin/env python3
# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
"""Build the model directory that c7x-llm (board tool of t3-c7x-llm-firmware) downloads from, e.g. for
https://packages.t3gemstone.org/llm-models/:

  llm-models/
    index.json                 model list read by "c7x-llm list/pull/run" (format 1)
    README.md                  what the directory is, licenses, how to use it
    SHA256SUMS                 sha256 of every file below (sha256sum -c SHA256SUMS)
    <model>/
      model_c7x.bin            INT8 blob for the C7x engine (task host:pack-qwen)
      tokenizer.json           Hugging Face tokenizer of the original model
      LICENSE                  license of the original model
      README.md                source (repository, revision), modification notice, license

usage: models_site.py [--zip ZIP] OUT NAME=DIR [NAME=DIR ...]
  NAME: one of the models below; DIR: its Hugging Face directory (task host:download) with model_c7x.bin from task host:pack-qwen.
  The blobs are hard-linked into OUT when possible (same file system), else copied. Upload OUT as it is (e.g. rsync -av OUT/ server:llm-models/).
  --zip ZIP: also write OUT as one archive ZIP (+ ZIP.sha256) whose top directory is the name of OUT: unzip it in the web root.
  The archive is reproducible (sorted entries, fixed time stamps), so the same models give the same file."""
import sys, os, json, struct, hashlib, shutil, zipfile

# what the board tool needs to know about each model; source = Hugging Face repository and the revision task host:download pins
MODELS = {
    'qwen2.5-0.5b-instruct': dict(type='chat', source='Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775',
                                  description='Qwen2.5 0.5B Instruct, chat (INT8)', license='Apache-2.0',
                                  system='You are Qwen, created by Alibaba Cloud. You are a helpful assistant.', eos=[151645, 151643]),
    'qwen2.5-0.5b': dict(type='text', source='Qwen/Qwen2.5-0.5B', revision='060db6499f32faf8b98477b0a26969ef7d8b9987',
                         description='Qwen2.5 0.5B base, text completion (INT8)', license='Apache-2.0', eos=[151643]),
    'qwen2.5-1.5b-instruct': dict(type='chat', source='Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
                                  description='Qwen2.5 1.5B Instruct, chat (INT8; 1536 MB weights window)', license='Apache-2.0',
                                  system='You are Qwen, created by Alibaba Cloud. You are a helpful assistant.', eos=[151645, 151643]),
}
REPO = 'https://github.com/t3gemstone/c7x-llm'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for d in iter(lambda: f.read(8 << 20), b''): h.update(d)
    return h.hexdigest()


def put(src, dst):
    if os.path.exists(dst): os.remove(dst)
    try: os.link(src, dst)
    except OSError: shutil.copyfile(src, dst)


def model_readme(name, m, blob):
    return f"""# {name}

{m['description']}, for the C7x LLM engine of the T3 Gemstone O1 ([c7x-llm]({REPO}), package `t3-c7x-llm-firmware`).

On the board: `c7x-llm run {name}`

| | |
|---|---|
| Original model | [{m['source']}](https://huggingface.co/{m['source']}) at revision `{m['revision']}` |
| License | {m['license']} (`LICENSE`, from the original repository) |
| Blob | `model_c7x.bin`, header v{blob['version']}, {blob['layers']} layers, hidden size {blob['hidden']} |

**Modified files.** `model_c7x.bin` is not the original checkpoint: it was produced from `model.safetensors` of the revision above
by `task host:pack-qwen` of c7x-llm (`host/qwen/pack_model.py`): the weights are quantized to INT8 (SmoothQuant, per-column scales,
output shifts calibrated on `host/qwen/chunks.json`) and rearranged into tiles for the C7x/MMA. `tokenizer.json` and `LICENSE` are unchanged copies.
The model is distributed under the license of the original model; c7x-llm and this conversion are not endorsed by its authors.
"""


def site_readme(entries):
    rows = '\n'.join(f"| `{n}` | {m['type']} | {m['files']['model_c7x.bin']['size'] / 1e6:.0f} MB | [{m['source']}](https://huggingface.co/{m['source']}) | {m['license']} |"
                     for n, m in entries)
    return f"""# llm-models

Language models converted for the C7x LLM engine of the T3 Gemstone O1 ([c7x-llm]({REPO})). The board tool `c7x-llm` of the
`t3-c7x-llm-firmware` Debian package reads `index.json` and downloads from here:

```
c7x-llm list
c7x-llm run qwen2.5-0.5b-instruct
```

| Model | Type | Size | Original | License |
|---|---|---|---|---|
{rows}

Every model directory has the original license (`LICENSE`) and a `README.md` with the source revision and the changes. The files
are INT8 conversions of the original weights (modified files in the sense of the license). `SHA256SUMS` lists every file:
`sha256sum -c SHA256SUMS`.

Layout: `index.json` (format 1: `models[]` with `name`, `type` chat|text, `description`, `source`, `revision`, `license`,
`system`, `eos`, `files{{name: {{size, sha256}}}}`), and one directory per model with `model_c7x.bin`, `tokenizer.json`,
`LICENSE`, `README.md`.
"""


def make_zip(out, zpath, files):
    """FILES of OUT (paths relative to it) as one deflated archive (the INT8 blobs shrink by about 17 %, the tokenizers by about 70 %)"""
    top = os.path.basename(out.rstrip('/')); part = zpath + '.part'
    files = sorted(files)
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for d in sorted({os.path.dirname(f) for f in files if os.path.dirname(f)}):
            i = zipfile.ZipInfo(top + '/' + d + '/', (1980, 1, 1, 0, 0, 0)); i.external_attr = (0o40755 << 16) | 0x10; z.writestr(i, b'')
        for f in files:
            i = zipfile.ZipInfo(top + '/' + f, (1980, 1, 1, 0, 0, 0)); i.external_attr = 0o100644 << 16
            i.compress_type = zipfile.ZIP_DEFLATED
            with open(os.path.join(out, f), 'rb') as src, z.open(i, 'w', force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            print('  zip: %s' % f, flush=True)
    os.replace(part, zpath)
    h = sha256(zpath)
    with open(zpath + '.sha256', 'w') as f: f.write('%s  %s\n' % (h, os.path.basename(zpath)))
    print('-> %s (%d MB, sha256 %s)' % (zpath, os.path.getsize(zpath) >> 20, h))


def main():
    args = sys.argv[1:]; zpath = None
    if args[:1] == ['--zip'] and len(args) > 1: zpath = os.path.abspath(args[1]); args = args[2:]
    if len(args) < 2 or any('=' not in x for x in args[1:]): raise SystemExit(__doc__)
    out = os.path.abspath(args[0]); os.makedirs(out, exist_ok=True)
    entries = []
    for arg in args[1:]:
        name, src = arg.split('=', 1)
        if name not in MODELS: raise SystemExit('unknown model %s (known: %s)' % (name, ', '.join(MODELS)))
        m = dict(name=name, **MODELS[name]); src = os.path.abspath(os.path.expanduser(src))
        for f in ('model_c7x.bin', 'tokenizer.json', 'LICENSE'):
            if not os.path.isfile(os.path.join(src, f)):
                raise SystemExit('%s: %s not found (task host:download MODEL=%s WEIGHTS=false, task host:pack-qwen MODEL=%s)' % (name, os.path.join(src, f), name, name))
        rev = os.path.join(src, 'REVISION')
        if os.path.isfile(rev) and m['revision'] not in open(rev).read():
            raise SystemExit('%s: %s is not revision %s' % (name, src, m['revision']))
        magic, ver, nl, dim = struct.unpack('<4I', open(os.path.join(src, 'model_c7x.bin'), 'rb').read(16))
        if magic != 0x4C4C4D31: raise SystemExit('%s: model_c7x.bin is not a c7x-llm blob' % name)
        d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
        for f in ('model_c7x.bin', 'tokenizer.json', 'LICENSE'): put(os.path.join(src, f), os.path.join(d, f))
        open(os.path.join(d, 'README.md'), 'w').write(model_readme(name, m, dict(version=ver, layers=nl, hidden=dim)))
        m['files'] = {f: {'size': os.path.getsize(os.path.join(d, f)), 'sha256': sha256(os.path.join(d, f))}
                      for f in ('model_c7x.bin', 'tokenizer.json', 'LICENSE', 'README.md')}
        entries.append((name, m)); print('%-24s %s  %d MB' % (name, m['files']['model_c7x.bin']['sha256'][:16], m['files']['model_c7x.bin']['size'] >> 20))
    order = list(MODELS)
    entries.sort(key=lambda e: order.index(e[0]))
    json.dump({'format': 1, 'models': [m for _, m in entries]}, open(os.path.join(out, 'index.json'), 'w'), indent=1)
    open(os.path.join(out, 'README.md'), 'w').write(site_readme(entries))
    with open(os.path.join(out, 'SHA256SUMS'), 'w') as f:
        for n, m in entries:
            for fn, v in sorted(m['files'].items()): f.write('%s  %s/%s\n' % (v['sha256'], n, fn))
    print('-> %s (index.json, README.md, SHA256SUMS, %d models)' % (out, len(entries)))
    # only the files of this run: other files in OUT (models of an earlier run) are in neither index.json nor SHA256SUMS
    files = ['index.json', 'README.md', 'SHA256SUMS'] + [n + '/' + f for n, m in entries for f in m['files']]
    other = sorted(set(os.path.relpath(os.path.join(r, f), out) for r, _, fs in os.walk(out) for f in fs) - set(files))
    if other:
        print('WARNING: %s also has files that are not in index.json (left out of the zip; delete them before copying the directory):\n  %s'
              % (out, '\n  '.join(other)))
    if zpath: make_zip(out, zpath, files)


if __name__ == '__main__':
    main()
