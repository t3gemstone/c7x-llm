<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset=".meta/logo-dark.png" width="40%" />
        <source media="(prefers-color-scheme: light)" srcset=".meta/logo-light.png" width="40%" />
        <img alt="T3 Foundation" src=".meta/logo-light.png" width="40%" />
    </picture>
</p>

# T3 Gemstone C7x LLM

 [![T3 Foundation](./.meta/t3-foundation.svg)](https://www.t3vakfi.org/en) [![Documentation](https://img.shields.io/badge/Documentation-gray?style=flat&logo=Mintlify)](https://docs.t3gemstone.org/en/boards/o1/ai/llm/introduction) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![firmware](https://github.com/t3gemstone/c7x-llm/actions/workflows/firmware.yml/badge.svg)](https://github.com/t3gemstone/c7x-llm/actions/workflows/firmware.yml) [![Built with Devbox](https://www.jetify.com/img/devbox/shield_galaxy.svg)](https://www.jetify.com/devbox/docs/contributor-quickstart/)

## What is it?

An experimental inference engine that runs **LLMs and text-embedding models on the C7x DSP + MMA accelerator** of the TI AM67A (J722S) on the
**T3 Gemstone O1** board. Weights stay in DDR and are streamed to the 2 MB L2 SRAM by the DRU DMA while the MMA multiplies INT8; the A53 cores only tokenize and orchestrate.

> Status: research prototype, only tested on the T3 Gemstone O1. Two model families work, **one resident at a time**: Qwen2-family decoders
> (dimensions read from the packed model, tested with 0.5B and 1.5B) and Bilge-embedding-1B. Other models need engine changes first, see [docs/ADDING_MODELS.md](docs/ADDING_MODELS.md).

| Model | Kind | Speed | Quality |
|---|---|---|---|
| Qwen2.5-0.5B (base / Instruct) | decoder LLM, greedy | ~65 ms/token (≈15 tok/s) | next-token top-1 agrees with float in 94.5 % of 128 samples |
| Qwen2.5-1.5B-Instruct | decoder LLM, greedy | ~182 ms/token (≈5.5 tok/s), needs the 1536 MB carveout | emulator agrees with float in 40/42 samples; good English, weak Turkish (as the float model) |
| Bilge-embedding-1B | bidirectional text embedding | 0.16–0.23 s for 16–27 tokens, ~1.2 s for 128 | cos(float, C7x) 0.994–0.997 |

For comparison, llama.cpp on the four Cortex-A53 cores of the same board runs the same Qwen model at 2.5 tok/s (Q4_0) and 3.8 tok/s (Q8_0). Details: [docs/RESULTS.md](docs/RESULTS.md).

##### 1. Install jetify-devbox on the host computer (it provides go-task, Python, sshpass, ...).

```bash
user@host:$ curl -fsSL https://get.jetify.com/devbox | bash
```

##### 2. Activate the devbox shell and prepare the Python environment.

```bash
user@host:$ devbox shell
📦 devbox:c7x-llm> task host:setup
```

##### 3. Build and install the C7x firmware (needs a TI SDK with `vision_apps` and the C7000 compiler, **not** part of this repository; see [docs/SETUP.md](docs/SETUP.md)). Tested on the board: **TI Processor SDK RTOS 11.00.00.06** ([ti.com](https://www.ti.com/tool/download/PROCESSOR-SDK-RTOS-J722S/11.00.00.06)); `task firmware:sdk` downloads and extracts it.

```bash
# Show all available tasks and environment variables
📦 devbox:c7x-llm> task default

# Download TI Processor SDK RTOS 11.00.00.06 (2.4 GB) to .downloads/ and extract it to .ti/ti-processor-sdk-rtos-j722s-evm-11_00_00_06
# (both directories are in this repository and in .gitignore; nothing is installed to your home directory)
📦 devbox:c7x-llm> task firmware:sdk
#   or use an archive you already downloaded:  task firmware:sdk SDK_TARBALL=~/Downloads/ti-processor-sdk-rtos-j722s-evm-11_00_00_06.tar.gz
#   or skip this step and add SDK_DIR=/path/to/your/ti-processor-sdk-rtos-j722s-evm-11_00_00_06 to the commands below

# Install the TI C7000 compiler 5.0.0.LTS and the TI Arm compiler 3.2.2.LTS (main R5F) to .ti/
# (or give TOOLS=<directory that already contains ti-cgt-c7000_5.0.0.LTS and ti-cgt-armllvm_3.2.2.LTS> here and below)
📦 devbox:c7x-llm> task firmware:tools

# Apply the patches to the TI SDK, build; deploy builds the Debian package (both C7x cores and the main R5F) and installs it on the board (reboots it)
📦 devbox:c7x-llm> task firmware:patch
📦 devbox:c7x-llm> task firmware:build
📦 devbox:c7x-llm> task firmware:deploy
📦 devbox:c7x-llm> task board:install
```

The same steps run in GitHub Actions ([.github/workflows/firmware.yml](.github/workflows/firmware.yml)) on every push; the built firmware is attached to the run as an artifact.
Pushing a tag `v*` runs [.github/workflows/release.yml](.github/workflows/release.yml), which publishes a release with the firmware (Debian package, and the c71_0 firmware as a plain file), the packed Qwen2.5 models and their tokenizers, and `llm-models.zip` (the model server directory of these models).

**Or skip the build** and install the firmware of a [release](../../releases) (built with SDK 11.00.00.06); no TI SDK or compiler is needed.
One firmware runs every model: the models are separate files (step 5).

As a Debian package, on the board, from the Gemstone APT server:

```bash
gemstone@t3-gem-o1:~$ sudo apt update
gemstone@t3-gem-o1:~$ sudo apt install t3-c7x-llm-firmware
gemstone@t3-gem-o1:~$ sudo reboot
```

or from a release (on the board, or download it on the host and copy it over with `scp`):

```bash
gemstone@t3-gem-o1:~$ curl -fLO https://github.com/t3gemstone/c7x-llm/releases/download/v0.1.2/t3-c7x-llm-firmware_0.1.2_arm64.deb
gemstone@t3-gem-o1:~$ sudo apt install ./t3-c7x-llm-firmware_0.1.2_arm64.deb
gemstone@t3-gem-o1:~$ sudo reboot
```

The package needs no other package. It contains the LLM engine for **both C7x cores** (c71_0 and c71_1, one independent session each:
`C7X_CORE=1` on the host selects c71_1) and the main R5F firmware of the same SDK, which the C7x firmware needs. It installs them to
`/lib/firmware/c7x-llm/` and adds the overlay `k3-am67a-t3-gem-o1-c7x-llm.dtbo` (and the board image's Edge AI overlay, for the memory carveouts)
to `/boot/uEnv.txt`; no other firmware file is changed. While it is installed, Edge AI (TIDL) applications cannot use the C7x cores.
`sudo apt remove t3-c7x-llm-firmware` and a reboot bring back the previous firmware. `task firmware:deb` builds the package from your own build;
`task firmware:deploy` builds it and installs it on the board, so your own build runs on the same cores as the released package.

The package also installs the **`c7x-llm` command**: with it the board downloads and runs the models by itself, without the host tools
(steps 4–6 are then not needed). It reads the model list of [packages.t3gemstone.org/llm-models](https://packages.t3gemstone.org/llm-models/):

```bash
gemstone@t3-gem-o1:~$ c7x-llm list                                    # models on the server (* downloaded, L loaded)
gemstone@t3-gem-o1:~$ c7x-llm run qwen2.5-0.5b-instruct               # download (sha256 checked), load, chat
gemstone@t3-gem-o1:~$ c7x-llm run qwen2.5-0.5b-instruct "Who wrote Hamlet?"   # one answer
gemstone@t3-gem-o1:~$ c7x-llm run qwen2.5-0.5b --max-tokens 24 "The capital of Turkey is"  # base model: continues the text
gemstone@t3-gem-o1:~$ c7x-llm window 1536 && sudo reboot              # weights window for qwen2.5-1.5b-instruct (Linux: 1 GB less RAM)
gemstone@t3-gem-o1:~$ c7x-llm status                                  # cores, weights window, loaded and downloaded models
gemstone@t3-gem-o1:~$ c7x-llm run ~/my-model                            # a directory on the board: model_c7x.bin + tokenizer.json
gemstone@t3-gem-o1:~$ c7x-llm run ~/qwen2.5-1.5b-instruct_c7x.bin   # a release file, qwen2.5-1.5b-instruct_tokenizer.json next to it
```

A path instead of a model name runs a model from the board's file system, without the model server: a blob file, or a directory with
`model_c7x.bin` (or one `*_c7x.bin`), for example the files of a release or a Hugging Face directory packed with `task host:pack-qwen` and
copied to the board (`scp -r`). The tokenizer is read from the same directory: `<model>_tokenizer.json` for `<model>_c7x.bin` (every
release has one for each model), else `tokenizer.json`; `--tokenizer <file>` gives another one (needed with the `c7x-llm` of 0.1.1 and
older). Chat or text completion follows from `manifest.json` or `generation_config.json` (Instruct models stop at `<|im_end|>`), else from
the file name (`instruct`/`chat`); `--type chat|text` sets it.

The commands run themselves through `sudo`. Each run takes a free C7x core (`--core 0|1` or `C7X_CORE` chooses one), so two chats can run
at the same time; both cores use the loaded model. Models are stored in `/var/lib/c7x-llm/models` (`c7x-llm rm <model>`;
`apt purge` deletes them). `--url <server or directory>` (or `C7X_LLM_MODELS_URL`) reads another model directory, e.g. a copy on a USB stick;
`task host:models-site` builds that directory from your own packed models, and `build/llm-models.zip` of it (one file to copy to the server or a stick);
every release has the `llm-models.zip` of its models.

With the host tools instead, after installing the package run on the host: `task board:install`.

Or install the package of a release from the host (copies it to the board, installs it with `dpkg -i` and reboots the board):

```bash
📦 devbox:c7x-llm> curl -fLO https://github.com/t3gemstone/c7x-llm/releases/download/v0.1.2/t3-c7x-llm-firmware_0.1.2_arm64.deb
📦 devbox:c7x-llm> curl -fLO https://github.com/t3gemstone/c7x-llm/releases/download/v0.1.2/t3-c7x-llm-firmware_0.1.2_arm64.deb.sha256
📦 devbox:c7x-llm> sha256sum -c t3-c7x-llm-firmware_0.1.2_arm64.deb.sha256
📦 devbox:c7x-llm> task board:deb DEB=t3-c7x-llm-firmware_0.1.2_arm64.deb
📦 devbox:c7x-llm> task board:install
```

For another release, use its version: `t3-c7x-llm-firmware_<version>_arm64.deb` in `releases/download/v<version>/`.

##### 4. (Bilge-embedding-1B and Qwen2.5-1.5B only) Enlarge the weights carveout: 1024 MB for Bilge, 1536 MB for Qwen2.5-1.5B (Linux keeps about 1.5 GB). This changes the board's boot configuration, read [docs/SETUP.md](docs/SETUP.md) first.

Run `c7x-llm window 1024` (or `1536`) and `sudo reboot` on the board; `c7x-llm window 512` goes back. Or from the host (use only one of the two ways):

```bash
📦 devbox:c7x-llm> task board:overlay SIZE=1536
📦 devbox:c7x-llm> task board:reboot
```

##### 5. Get a model, copy it to the board and activate it.

Packed Qwen2.5 models (and the firmware) are attached to the [releases](../../releases): `qwen2.5-0.5b_c7x.bin`, `qwen2.5-0.5b-instruct_c7x.bin`
and `qwen2.5-1.5b-instruct_c7x.bin` (needs step 4 with SIZE=1536), each with `<model>_tokenizer.json` (used by `c7x-llm run` on the board, see above).
The host tools read the tokenizer from a Hugging Face directory instead, which `WEIGHTS=false` downloads without the weights:

```bash
📦 devbox:c7x-llm> curl -fLO https://github.com/t3gemstone/c7x-llm/releases/latest/download/qwen2.5-1.5b-instruct_c7x.bin
📦 devbox:c7x-llm> curl -fLO https://github.com/t3gemstone/c7x-llm/releases/latest/download/qwen2.5-1.5b-instruct_c7x.bin.sha256
📦 devbox:c7x-llm> sha256sum -c qwen2.5-1.5b-instruct_c7x.bin.sha256
📦 devbox:c7x-llm> task board:upload BLOB=qwen2.5-1.5b-instruct_c7x.bin
📦 devbox:c7x-llm> task board:model NAME=qwen2.5-1.5b-instruct_c7x.bin

# Tokenizer for task host:chat (the same for all Qwen2.5 Instruct sizes); for task host:generate use MODEL=qwen2.5-0.5b
📦 devbox:c7x-llm> task host:download MODEL=qwen2.5-0.5b-instruct WEIGHTS=false
```

To pack them yourself, `task host:download` fetches the checkpoints from Hugging Face at pinned revisions (MODEL=qwen2.5-0.5b,
qwen2.5-0.5b-instruct or qwen2.5-1.5b-instruct; QWEN_DIR=<dir> for any other Qwen2-family checkpoint):

```bash
# Qwen2.5-0.5B base model (text continuation, task host:generate) -> $C7X_WORK/model
📦 devbox:c7x-llm> task host:download MODEL=qwen2.5-0.5b
📦 devbox:c7x-llm> task host:pack-qwen MODEL=qwen2.5-0.5b
📦 devbox:c7x-llm> task board:upload BLOB=$C7X_WORK/model/model_c7x.bin
📦 devbox:c7x-llm> task board:model NAME=model_c7x.bin

# Instruct model for task host:chat (stored under another name on the board) -> $C7X_WORK/model_instruct
📦 devbox:c7x-llm> task host:download MODEL=qwen2.5-0.5b-instruct
📦 devbox:c7x-llm> task host:pack-qwen MODEL=qwen2.5-0.5b-instruct
📦 devbox:c7x-llm> task board:upload BLOB=$C7X_WORK/model_instruct/model_c7x.bin NAME=model_instruct.bin
📦 devbox:c7x-llm> task board:model NAME=model_instruct.bin

# Qwen2.5-1.5B-Instruct (needs step 4 with SIZE=1536; packing takes about 30 min on 8 cores and about 11 GB of RAM) -> $C7X_WORK/model_1p5_instruct
📦 devbox:c7x-llm> task host:download MODEL=qwen2.5-1.5b-instruct
📦 devbox:c7x-llm> task host:pack-qwen MODEL=qwen2.5-1.5b-instruct
📦 devbox:c7x-llm> task board:upload BLOB=$C7X_WORK/model_1p5_instruct/model_c7x.bin NAME=model_1p5_instruct.bin
📦 devbox:c7x-llm> task board:model NAME=model_1p5_instruct.bin

# Bilge-embedding-1B (checkpoint in $C7X_WORK/bilge_model)
📦 devbox:c7x-llm> task host:pack-bilge
📦 devbox:c7x-llm> task host:export-embed
📦 devbox:c7x-llm> task board:upload-embed
📦 devbox:c7x-llm> task board:upload BLOB=$C7X_WORK/bilge/model_enc1.bin
📦 devbox:c7x-llm> task board:model NAME=model_enc1.bin
```

**Other Hugging Face models.** Any Qwen2-family checkpoint that uses the Qwen2.5 tokenizer and fits the engine limits can be packed the same way
(Qwen2.5-Coder-0.5B/1.5B, fine-tunes of Qwen2.5-0.5B/1.5B that keep its tokenizer, ...). Check its `config.json` before downloading the weights:

| Field | Required |
|---|---|
| `architectures` | `Qwen2ForCausalLM` |
| `tie_word_embeddings` | `true` |
| `hidden_size` | ≤ 2048, a multiple of 128 (`num_attention_heads` × head dim = `hidden_size`, head dim 64 or 128) |
| `intermediate_size` | ≤ 12288 |
| `num_hidden_layers` | ≤ 64 |
| `vocab_size` | a multiple of 128 (Qwen2.5: 151936) |
| weights | a single `model.safetensors`; the INT8 blob is about half the bf16 file and must fit the carveout (step 4) |
| `tokenizer.json` | the same as Qwen2.5's (the calibration texts in `host/qwen/chunks.json` and the chat tools use Qwen2.5 token ids) |

```bash
# Hugging Face CLI in the project's Python environment
📦 devbox:c7x-llm> $C7X_WORK/venv/bin/pip install -U huggingface_hub
📦 devbox:c7x-llm> $C7X_WORK/venv/bin/hf download Qwen/Qwen2.5-Coder-0.5B-Instruct --local-dir $C7X_WORK/qwen2.5-coder-0.5b-instruct
#   add --revision <commit> to pin a version; gated models need "hf auth login" first

# Same tokenizer as Qwen2.5? (all Qwen2.5 sizes: c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539)
📦 devbox:c7x-llm> sha256sum $C7X_WORK/qwen2.5-coder-0.5b-instruct/tokenizer.json

📦 devbox:c7x-llm> task host:pack-qwen QWEN_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct
📦 devbox:c7x-llm> task board:upload BLOB=$C7X_WORK/qwen2.5-coder-0.5b-instruct/model_c7x.bin NAME=coder_0p5_instruct.bin
📦 devbox:c7x-llm> task board:model NAME=coder_0p5_instruct.bin

# Chat with it (an Instruct model), or continue a text (a base model)
📦 devbox:c7x-llm> C7X_INSTRUCT_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct task host:chat
📦 devbox:c7x-llm> C7X_QWEN_DIR=$C7X_WORK/qwen2.5-coder-0.5b-instruct task host:generate PROMPT="def fibonacci(n):"
```

The packer stops on an untied `lm_head`; the engine checks the other limits when the blob is loaded and prints `unsupported model ... error N`
in `task board:status`. Other architectures need engine changes, see [docs/ADDING_MODELS.md](docs/ADDING_MODELS.md).
Bilge-embedding-1B is gated on Hugging Face: accept its license on [its page](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B), then
`hf auth login` and `hf download BILGEM-AI/Bilge-embedding-1B --local-dir $C7X_WORK/bilge_model`.

##### 6. Use it.

```bash
# Continue a text with the base model
📦 devbox:c7x-llm> task host:generate PROMPT="The capital of Turkey is" N=24

# Chat with an Instruct model (history is kept on the device; it is saved to ~/.c7x_chat_history.json)
📦 devbox:c7x-llm> task host:chat

# Embeddings: similarity of texts, or the passages of a PDF closest to a question
📦 devbox:c7x-llm> task host:embed-sts TEXTS="Yarınki toplantı iptal edildi.|Yarın planlanan görüşme yapılmayacak."
📦 devbox:c7x-llm> task host:embed-file QUESTION="T3 Gemstone O1 nedir?" FILE=datasheet.pdf TOP=3

# Show the carveout, the C7x state and the trace; go back to the stock firmware
📦 devbox:c7x-llm> task board:status
📦 devbox:c7x-llm> task board:rollback-firmware
```

Configuration is by environment variables: `C7X_HOST` (default `192.168.7.2`), `C7X_USER` (default `gemstone`), `C7X_WORK` (host working directory, default `~/c7x-llm-work`),
and optionally `C7X_SSH_PASS` / `C7X_SUDO_PASS` (prefer SSH keys and passwordless sudo for the scripts) and `C7X_CORE` (C7x core that runs the
requests: `0` = c71_0, default; `1` = c71_1; both cores share the loaded model and run independent sessions).

# Repository layout

```
Taskfile.yml      entry point (includes firmware/, board/, host/; every step is a task, see "task default")
firmware/         llm_engine.c (the C7x task), patches/ for the TI SDK; Taskfile: SDK download, patch, build, deploy
board/            Python tools that run on the board (weight loader, RPMsg clients), c7x.sh (ssh/scp/sudo access used by the tasks),
                  cli/ (the c7x-llm command of the Debian package)
host/             packers (HF checkpoint -> INT8 blob), numpy references and quantization emulators, chat / embedding tools
models/           notes per model family
docs/             setup, architecture, results, how to add models
```

# Safety notes

* Both C7x cores and the main R5F run the firmware of this project, installed as the Debian package (from the APT server, a release, or your own build with `task firmware:deploy`). `task board:rollback-firmware` (or `sudo apt remove t3-c7x-llm-firmware` and a reboot) restores the stock one.
* The package changes no firmware file of the board image or of `t3-edgeai-firmware` (the `/lib/firmware/j722s-*-fw` links): a device-tree overlay selects its files, so upgrading `t3-edgeai-firmware` does not undo it. `task board:deb` and `task board:rollback-firmware` set `j722s-c71_0-fw` back to the stock firmware if the earlier `task firmware:deploy`, which installed only the c71_0 firmware through that link, changed it.
* The package brings the firmware of every IPC core (both C7x cores and the main R5F) from one SDK build, so it does not depend on the version of `t3-edgeai-firmware` (the board does not need that package). It needs the memory carveouts of the board image's Edge AI overlay (`k3-am67a-t3-gem-o1-edgeai-apps.dtbo`), and `task firmware:deb` checks that each image is linked to its carveout. Tested on the board with TI SDK 11.00.00.06 only; see [docs/SETUP.md](docs/SETUP.md) for other SDK versions.
* The weight loader writes physical memory through `/dev/mem` as root. Use it only on a development board.
* Packing reads third-party models; respect their licenses (check every model you use). The releases (and the `llm-models` directory) contain INT8
  conversions of Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct (Apache-2.0, `LICENSE-Qwen2.5.txt`) and their tokenizers;
  no other weights (Bilge-embedding-1B included) are distributed.

# Troubleshooting

#### 1. The engine does not answer after a reboot

A boot race sometimes leaves the engine task unstarted. Check with `task board:status` (a line `eng: waiting for weights` must be present), and reboot the board once more with `task board:reboot` (on the board: `sudo reboot`; `c7x-llm status` shows both cores).

#### 2. Weights are gone after a reboot

The weight window is plain DDR. A warm reboot often keeps it, a power cycle does not. `task board:status` shows `weights found` when a model is there; otherwise load it again with `task board:model NAME=...` (a few seconds). `c7x-llm run` loads it again by itself.

#### 3. Two chat sessions at the same time

Each C7x core serves one request at a time. There are two cores: `c7x-llm run` takes a free one by itself (and says so
when both are in use); the host tools use `C7X_CORE=0|1`. If a host client hangs, run `sudo pkill -f rpc_client.py` on the board.

# License

Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org

Apache-2.0, see [LICENSE](LICENSE). The TI SDK, MMALIB and the TI compiler are **not** covered by this license and are not part of this repository;
the firmware files of the releases are built with them and contain code of the TI SDK, which stays under TI's license terms.
