# Setup

## Requirements
* T3 Gemstone O1 (AM67A / J722S), Ubuntu with kernel 6.12, root access, SSH. Other J722S/AM67A boards: untested (memory map may differ).
* Host: Linux, Python 3.10+, `numpy`, `tokenizers` (and `pdftotext` for `embed.py file`), `sshpass` only if you use password SSH.
* A TI SDK that contains `vision_apps`, MMALIB and TIOVX, plus the TI C7000 code generation tools 5.0.0.LTS. Obtain them from TI;
  for an 11.0.x board `task firmware:sdk` downloads `ti-processor-sdk-rtos-j722s-evm-11_00_00_06.tar.gz`
  ([ti.com](https://www.ti.com/tool/download/PROCESSOR-SDK-RTOS-J722S/11.00.00.06)) to `.downloads/` in this repository and extracts it to `.ti/`
  (`SDK_TARBALL=<file>` to use an archive you already have; `SDK_DIR=<dir>` on any firmware task to use an SDK you already extracted).
  `task firmware:tools` downloads the compilers (C7000 5.0.0.LTS, and TI Arm Clang 3.2.2.LTS for the main R5F firmware of the Debian package)
  to `.downloads/` and installs them to `.ti/` with TI's installers (`TOOLS=<dir>` to use another directory or compilers you already have). Both directories are in `.gitignore`; nothing is installed to the home directory, and
  `.downloads/` (2.5 GB) can be deleted once the SDK is extracted.
  Tested on the board with 5.0.0.LTS (the version the SDK names, used by `task firmware:tools` and CI) and with 5.0.1.LTS placed under the
  name `ti-cgt-c7000_5.0.0.LTS`: the code differs slightly, the tokens, speed and accuracy (Qwen2.5-1.5B 27/32) are the same.
  Recommended: **`ti-processor-sdk-rtos-j722s-evm-11_00_00_06`** (TI Processor SDK RTOS, tested on the board; the first build takes about 18 min
  because it compiles TIDL from source). `ti-firmware-builder-j722s-evm-11_00_00_06` has the same C7x sources and gives the same firmware
  (same layout and tokens; only embedded source paths differ) with a shorter first build (~7 min). `ti-processor-sdk-rtos-j722s-evm-11_02_02_04`
  builds; it was not tested on the board (see below).
  The Linux SDK (`ti-processor-sdk-linux-edgeai-*`) is **not** enough: it has no C7x sources, MMALIB or compiler.
* **The version of `t3-edgeai-firmware` does not matter** (the board does not even need that package): the Debian package (also `task firmware:deploy`)
  runs the firmware of one SDK build on every IPC core (both C7x cores and the main R5F; the MCU R5F is offline in the board image), so their
  shared-memory layout always agrees. What the firmware needs from the board image are the memory carveouts of its Edge AI overlay
  (`k3-am67a-t3-gem-o1-edgeai-apps.dtbo`): each core's code at `0xA2100000` (main R5F), `0xAD100000` (c71_0), `0xB1100000` (c71_1), which
  `task firmware:deb` checks, the shared areas in `0xA7000000`–`0xACFFFFFF` (96 MB) and the IPC vrings at `0xA5000000` (32 MB).
  Tested on the board: SDK 11.00.00.06. Between 11.00 and 11.02 the layout of the shared areas moved, but stays inside the same carveouts:

  | section | 11.00 | 11.02 |
  |---|---|---|
  | remote core log | `0xA7000000` | `0xA7C00000` |
  | TIOVX object descriptors | `0xA7040000`, 63.75 MB | `0xA7000000`, 8 MB |
  | file I/O | `0xAB000000` | `0xA7800000` |
  | RTOS IPC vrings | `0xA5000000`, 32 MB | `0xA5000000`, 16 MB (per-pair vrings at the same offsets) |

  This matters only when cores of different SDK versions run together (e.g. a c71_0 firmware next to the stock firmware of
  `t3-edgeai-firmware` on the other cores, as earlier versions of `task firmware:deploy` installed it). An 11.02 build was not tested on the board.
  Its own placement (`0xAD100000`, resource table, the weight window) is the same in both. 11.02 also maps the C7x L2 SRAM as cacheable (11.00: device memory); the engine writes back / invalidates around every DMA, but this was not tested on the board yet.

## 1. Firmware
```
task firmware:sdk                       # or give SDK_DIR=/path/to/your/sdk to the tasks below
task firmware:tools                     # or give TOOLS=/path/to/dir/with/ti-cgt-c7000_5.0.0.LTS to the build
task firmware:patch
task firmware:build                     # first run also builds app_utils, vxlib, tiovx, tidl_lib, ptk (~18 min); later STEP=fw
task firmware:deploy                    # builds the Debian package (task firmware:deb), installs it on the board (task board:deb), reboots
task board:install
```
Without the SDK: every release has the firmware built by CI (SDK 11.00.00.06, C7000 5.0.0.LTS),
as a Debian package and as a plain file. The package (on the board; it depends on no other package):
```
sudo apt install ./t3-c7x-llm-firmware_<version>_arm64.deb
sudo reboot
```
It installs `/lib/firmware/c7x-llm/vx_app_rtos_linux_{c7x_1,c7x_2,mcu2_0}.out` (the engine for c71_0 and c71_1, and the vision_apps firmware of
the main R5F: the C7x firmware waits for every IPC core at start-up, so the R5F has to run the firmware of the same SDK) and
`/usr/lib/t3-c7x-llm-firmware/k3-am67a-t3-gem-o1-c7x-llm.dtbo`. `postinst` copies the overlay to `/boot/overlays` (FAT partition) and appends it to the
`overlays=` line of `/boot/uEnv.txt` (idempotent), with the board image's `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` (memory carveouts of the remote
cores) if no Edge AI overlay is there yet. The overlay sets only `firmware-name` of `&c7x_0`, `&c7x_1` and `&main_r5fss0_core0` (source
`firmware/deb/k3-am67a-t3-gem-o1-c7x-llm.dtso`), so no firmware file of the image or of `t3-edgeai-firmware` is changed and both can stay installed.
A dpkg trigger on `/lib/firmware/vision_apps_eaik` puts the Edge AI overlay back if removing `t3-edgeai-firmware` takes it out. `apt remove` takes
the overlays out again (only the Edge AI overlay that the package added, and only if `t3-edgeai-firmware` is not installed). Tested on the board:
install next to `t3-edgeai-firmware`, removal of `t3-edgeai-firmware`, removal of the package (uEnv.txt as before), install on a clean image.
`task firmware:deb [FW=…] [FW2=…] [FW3=…] [PKG_VERSION=<version>]` builds the package (needs `dpkg-deb` and `dtc`) from `task firmware:build`
(default CORES="c7x_1 c7x_2 mcu2_0"; the R5F needs TI Arm Clang 3.2.2.LTS, installed by `task firmware:tools`); CI builds it on every push.
`task firmware:deploy` (same variables) builds it and runs `task board:deb DEB=<package>`, which copies it to the board, installs it with
`dpkg -i` (which also reinstalls a new build of the same version) and reboots the board, so a firmware built on the host runs on both C7x cores
and the main R5F exactly like the released package. The package of a release can be installed from the host the same way (no SDK needed):
```
curl -fLO https://github.com/t3gemstone/c7x-llm/releases/download/v<version>/t3-c7x-llm-firmware_<version>_arm64.deb
curl -fLO https://github.com/t3gemstone/c7x-llm/releases/download/v<version>/t3-c7x-llm-firmware_<version>_arm64.deb.sha256
sha256sum -c t3-c7x-llm-firmware_<version>_arm64.deb.sha256
task board:deb DEB=t3-c7x-llm-firmware_<version>_arm64.deb
task board:install
```
`task board:rollback-firmware` removes the package. Releases also have the c71_0 firmware as a plain file (`vx_app_rtos_linux_c7x_1.out`, the
same as in the package). Earlier versions of `task firmware:deploy` installed only that file, as `/lib/firmware/j722s-c71_0-fw` (a link of
`t3-edgeai-firmware`); `task board:deb` and `task board:rollback-firmware` set that link back to the stock firmware.
The firmware gets a new MMU region `0x120000000 -> 0x8A0000000` (1.5 GB, non-cacheable) which is the weight window written by the A53;
only the part reserved by the carveout below is used.
A known race at boot sometimes leaves the engine task unstarted; `task board:status` shows it, a second `task board:reboot` fixes it.

## 2. Memory carveout (changes the board's boot configuration)
The stock EdgeAI overlay reserves 512 MB at `0x8A0000000` (`vision_apps_shared-memories`). Qwen2.5-0.5B INT8 (475 MB) fits;
Bilge-embedding-1B (940 MB) needs 1024 MB, Qwen2.5-1.5B (1477 MB) needs 1536 MB, which is the maximum (the DDR ends at `0x900000000`).
`task board:overlay SIZE=1024` (or `SIZE=1536`) does the following steps on the board (the stock overlay is not modified):
```
python3 make_overlay.py /boot/overlays/k3-am67a-t3-gem-o1-edgeai-apps.dtbo /boot/overlays/k3-am67a-t3-gem-o1-edgeai-apps-1g.dtbo 1024   # -1536m.dtbo for 1536
cp /boot/uEnv.txt /boot/uEnv.txt.bak-c7x-llm            # only the first time
sed -i -E '/^overlays=/s/edgeai-apps(-[0-9]+[gm])?\.dtbo/edgeai-apps-1g.dtbo/' /boot/uEnv.txt
reboot
```
Expected afterwards: `/proc/iomem` shows `8a0000000-8dfffffff : reserved` (1024) or `8a0000000-8ffffffff : reserved` (1536).
Linux keeps about 2 GB with 1024 MB and about 1.5 GB with 1536 MB.
**Rollback** (if it does not boot, edit the SD card on another machine): `cp /boot/uEnv.txt.bak-c7x-llm /boot/uEnv.txt`,
or run `task board:overlay SIZE=1024` again to go back to 1 GB.

`c7x-llm window 1024|1536` on the board (Debian package) does the same without changing the Edge AI overlay: it copies
`/usr/lib/t3-c7x-llm-firmware/k3-am67a-t3-gem-o1-c7x-llm-window-{1g,1536m}.dtbo` (source `firmware/deb/k3-am67a-t3-gem-o1-c7x-llm-window.dtso.in`)
to `/boot/overlays` and appends it to the `overlays=` line after the Edge AI overlay, whose `vision_apps_shared-memories` node it resizes
(target `/reserved-memory`, so U-Boot can apply it in any order; `postinst` keeps it last). `c7x-llm window 512` takes it out again, and
removing the package takes it out as well. Tested on the board: 512 → 1536 MB (Linux 2517 → 1494 MB), Qwen2.5-1.5B-Instruct on both cores, back to 512.
Use one of the two ways: the window overlay comes after a `-1g`/`-1536m` Edge AI overlay of `task board:overlay`, so its size wins, and
`c7x-llm window 512` warns that the `task board:overlay` size stays (undo that one as described above).

## 3. Models
Pack on the host (this reads the HF checkpoint directory, calibrates, writes an INT8 blob):
```
export C7X_WORK=~/c7x-llm-work
task host:download MODEL=qwen2.5-0.5b-instruct                             # pinned Hugging Face revision -> $C7X_WORK/model_instruct
task host:pack-qwen MODEL=qwen2.5-0.5b-instruct                             # Qwen2-family -> model_c7x.bin (or QWEN_DIR=<any HF directory>)
python host/bilge/pack_bilge.py                                            # Bilge -> $C7X_WORK/bilge/model_enc1.bin
task board:upload BLOB=<blob>;  task board:model NAME=<blob file name>
```
Or take a packed Qwen2.5 blob from a release (`qwen2.5-0.5b_c7x.bin`, `qwen2.5-0.5b-instruct_c7x.bin`, `qwen2.5-1.5b-instruct_c7x.bin`, each with a `.sha256`,
a `<model>_tokenizer.json` for `c7x-llm` on the board and a `<model>_pack.log`) and download only the tokenizer for the host tools: `task host:download MODEL=qwen2.5-0.5b-instruct WEIGHTS=false` (`task host:chat`)
or `MODEL=qwen2.5-0.5b WEIGHTS=false` (`task host:generate`).
Bilge additionally needs its bf16 embedding table on the board: `task host:export-embed` then `task board:upload-embed` (writes `~/embed_bf16.bin`, the raw `embed_tokens.weight` tensor).

Another Hugging Face checkpoint (README step 5 has the full list of requirements): `Qwen2ForCausalLM`, tied embeddings, the Qwen2.5 tokenizer
(`tokenizer.json` sha256 `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539`), a single `model.safetensors`, the limits in [ADDING_MODELS.md](ADDING_MODELS.md).
```
$C7X_WORK/venv/bin/pip install -U huggingface_hub
$C7X_WORK/venv/bin/hf download Qwen/Qwen2.5-Coder-0.5B-Instruct --local-dir $C7X_WORK/qwen2.5-coder-0.5b-instruct   # --revision <commit> to pin
task host:pack-qwen QWEN_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct
task board:upload BLOB=$C7X_WORK/qwen2.5-coder-0.5b-instruct/model_c7x.bin NAME=coder_0p5_instruct.bin
task board:model NAME=coder_0p5_instruct.bin
C7X_INSTRUCT_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct task host:chat                 # tokenizer dir for chat (default $C7X_WORK/model_instruct)
C7X_QWEN_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct task host:generate PROMPT="..."    # tokenizer dir for generate (default $C7X_WORK/model)
```
Bilge-embedding-1B is gated: accept its license on Hugging Face, `hf auth login`, then `hf download BILGEM-AI/Bilge-embedding-1B --local-dir $C7X_WORK/bilge_model`.

## 4. Board tool `c7x-llm` (Debian package)
`/usr/bin/c7x-llm` (`board/cli/c7x_llm.py`, `board/cli/bpe.py`; Python standard library only) runs the models on the board without the host:
`list`, `pull <model>`, `run <model> [prompt]`, `load <model>`, `status`, `rm <model>`, `window <MB>` (`c7x-llm --help`).
- **Model directory** (`--url` / `C7X_LLM_MODELS_URL`, default `https://packages.t3gemstone.org/llm-models/`; a local directory works too):
  ```
  llm-models/index.json             {"format": 1, "models": [{"name", "type": "chat"|"text", "description", "source", "revision",
                                      "license", "system", "eos": [ids], "files": {"<file>": {"size", "sha256"}}}]}
  llm-models/README.md, SHA256SUMS  licenses and sources; sha256 of every file
  llm-models/<name>/model_c7x.bin   blob (header v2), tokenizer.json, LICENSE, README.md (source revision, modification notice)
  ```
  `task host:models-site [OUT=…] [MODELS="…"] [ZIP=false]` builds it from the packed models (`host/tools/models_site.py`; the blobs are
  hard-linked) and the archive `OUT.zip` + `OUT.zip.sha256` (deflate: about 2 GB for the three models; top directory `llm-models/`, sorted
  entries and fixed time stamps, so the same models give the same file). Upload the directory as it is
  (`rsync -av --delete build/llm-models/ <server>:<web root>/llm-models/`), or copy the zip and `unzip` it in the web root. A model name or file name in the index
  that is not a plain name is skipped; `c7x-llm` refuses blob header versions the firmware does not read.
- **Download**: to `/var/lib/c7x-llm/models/<name>/` with resume (`.part`, HTTP Range) and a size and sha256 check; `manifest.json`
  (its index entry) is written last, so only complete models count as downloaded. `apt remove` keeps the models, `apt purge` deletes them.
- **Load**: like `board/loader.py` (header word cleared first, the header written last, then `rescan` of both cores). Which model
  is loaded is found by comparing the header and 16 blocks of the weights window with the downloaded files (so it is known after a warm
  reboot too). A model is loaded only while no core is in use.
- **Run**: one lock per core (`/run/c7x-llm/core<N>.lock`, flock); a run takes the core it is given or the first free one. Chat models
  use ChatML with the system prompt of the index (`--system` changes it); the KV cache stays on the core between turns, the oldest turns
  are dropped when the context (1024 tokens, read from the trace) is full. Greedy decoding, 4 tokens per RPMsg call so that the answer
  is printed as it comes (as fast as 100 per call: 13.1 vs 13.3 tokens/s for Qwen2.5-0.5B-Instruct; Qwen2.5-1.5B-Instruct 5.4 tokens/s).
- **Local models**: `run`/`load` take a path instead of a name (anything with a `/`, a leading `~` or an existing file): a blob file
  (tokenizer: `--tokenizer`, default `<model>_tokenizer.json` for `<model>_c7x.bin` as in the releases, else `tokenizer.json` in the
  same directory) or a directory with `model_c7x.bin` or exactly one
  `*_c7x.bin`. The header is checked before loading. Type and stop tokens come from `manifest.json` (a copied c7x-llm model directory),
  else from `generation_config.json` (`eos_token_id`; `<|im_end|>` among them = chat), else from the file name; `--type` and `--system`
  override them (default system prompt for local chat models: "You are a helpful assistant."). The last loaded path is kept in
  `/var/lib/c7x-llm/loaded.json`, so `status` and a later `run` recognize it. Tested on the board with a Hugging Face directory
  (model_c7x.bin, tokenizer.json, generation_config.json), a release blob with `--tokenizer` and with `<model>_tokenizer.json` next to it, `--type text`, and the error cases
  (missing path, no blob, no tokenizer, not a blob).
- **Tokenizer**: `board/cli/bpe.py`, a byte-level BPE with the Qwen2 pre-tokenizer written out by hand (the board has neither `tokenizers`
  nor `regex`). `task host:check-bpe` (and CI) compares it with the `tokenizers` library on 3053 texts (Turkish, code, emoji, random
  strings, the calibration texts): identical ids and decoded text.

## Stock firmware rollback
`task board:rollback-firmware` (removes the `t3-c7x-llm-firmware` package if it is installed), or on the board `sudo apt remove t3-c7x-llm-firmware`
