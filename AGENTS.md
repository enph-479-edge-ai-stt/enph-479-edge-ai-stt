# AGENTS.md

Software monorepo for an FPGA speech-recognition system, ENPH 479 capstone (UBC Engineering Physics, 2026W). Team: Kai Asaoka, Sudharshan Kannan, Andrew Du, Anubhav Saini.

Reproduces Lee et al., "FPGA-Based Low-Power Speech Recognition with Recurrent Neural Networks" (arXiv:1610.00552) on a modern board: a deep LSTM acoustic model trained with CTC, a character-level LSTM language model, and a KenLM trigram word LM, fused by N-best beam search. Quantized RNN inference runs on the FPGA fabric of a Kria KV260; everything else runs on the board's ARM cores under Linux.

## Roadmap

The end goal is the live, real-time system. Build for the current term's target first:

- **Term 1 (September to January), current:** the hardware runs the trained RNN on test data fed in statically from audio files. Effectively `model.score()` on audio files, with the fabric doing the RNN math. Offline, no live audio.
- **Term 2 (January to April):** real-time processing (mic capture, streaming, the live demo). Don't build real-time pieces before term 2.

## Three verticals

The repo is split by the three things that get built, each with its own toolchain and its own machine. The verticals share contracts and the code more than one of them runs (through `shared/`), never each other's code, and not a build environment.

| Vertical | Folder | Runs on | Produces |
|---|---|---|---|
| 1. Training data + ML | `training/` | Google Colab (GPU) / any PC | Quantized weights, packed as weight images for the fabric (`am_fabric.mem` + `am_fabric.json`, and `cm_fabric.*` for the char-LM) |
| 2. Hardware + flashing to FPGA | `hardware/` | Local Linux box with Vivado | Bitstream (`.bit` + `.hwh`) |
| 3. Runtime on the SoM Linux | `runtime/` | KV260 ARM cores, Ubuntu + PYNQ | The live mic-to-browser demo |

`shared/` holds the cross-vertical contracts (feature spec, fixed-point formats, weight image layout, golden vectors) and the `stt-shared` Python package (`shared/src/shared/`: the vocab, the decoder, and the constants both sides must agree on: the feature spec, the weight image's widths and the decode test sample), the code both training and the runtime run. Nothing in `shared/` belongs to one vertical.

**Hard invariant — no cross-vertical imports.** `training/`, `hardware/`, and `runtime/` must never import from, or otherwise depend on, one another. Anything two verticals both need lives in `shared/`, and in `shared/` only: the verticals depend on `shared/`, never on each other. They run on different machines and Python versions, so a cross-vertical import would not even resolve. Code in `shared/` has to run on all of them: Python 3.10 (the board's), numpy only, no torch.

```
offline (PC + GPU)
  audio -> features -> LSTM+CTC training -> 6-bit fine-tune -> weight image (am_fabric.mem)
  text  -> char-LM (LSTM) training   -> 6-bit fine-tune -> weight image (cm_fabric.mem)
  text  -> word-LM (KenLM trigram)

offline (Vivado)
  hand-written RTL -> bitstream (.bit + .hwh)

on board (KV260)
  load the bitstream -> stream the weight images into the fabric's weight memory
  USB mic -> numpy features -> [fabric: AM + char-LM] -> beam search + word-LM -> websocket -> browser
```

The model is not compiled into the bitstream. The bitstream is the accelerator; the weights are data it is loaded with at startup.

### 1. `training/` (data + ML, Python)

Python package. Notebooks in `training/notebooks/` are thin launchers only; real code lives in modules so Colab sessions are disposable (clone, run, die).

What exists: `data` (LibriSpeech audio + LM-text download), `features` (123-dim log-mel filterbank + CMVN, computed on the fly), `lstm` (what the two models share: the network, the training loop with its fine-tune on 6-bit weights at the fabric's fixed-point grid, and `export`, which packs a 6-bit model into the weight image), `am` (the acoustic model's own parts: feature input, dataset, CTC loss, greedy CER), `cm` (the character model's own parts, the paper's char-LM: one-hot in, truncated BPTT over an EOS-joined stream of LM-text sentences, bits per character), `decode` (the torch side of decoding: the AM on int8 features and the CM on the GPU behind `shared.decode`'s search, WER, and tuning the LM weights on dev-clean), and three notebooks, `training/notebooks/am_training.ipynb`, `cm_training.ipynb` and `decode.ipynb`. Later stages (activation and cell quantization, the integer reference model) haven't started; don't scaffold them before they do.

- **One LSTM pipeline.** The AM and the CM are the same kind of network (LSTM stack + linear output layer), so the network class, the training loop, the quantized fine-tune and the export exist once, in `training/src/training/lstm/`. `am/` and `cm/` hold only what differs: how inputs are fed, the loss, and the evaluation. Don't copy pipeline code into a model's folder; if both models need it, it goes in `lstm/`.
- Data: LibriSpeech from OpenSLR 12. The AM trains on `train-clean-100` + `train-clean-360`, tune on `dev-clean`, touch `test-clean` once. The char-LM trains on a random sample of the normalized LibriSpeech LM text (OpenSLR 11, dev/test books excluded) and is scored in bits per character on the dev-clean transcripts.
- Colab: code in GitHub; each run copies the LibriSpeech archives from a cache folder on Google Drive (`MyDrive/enph479-stt/data/`, filled from OpenSLR by the first run) to `/content` scratch, extracts them there, and trains start to finish in one session (no checkpoints, no resume), then saves the final weights (`am.pt` with its CMVN, and `am_6bit.pt` from the 6-bit fine-tune; `cm.pt` and `cm_6bit.pt` for the char-LM), the training logs and the 6-bit model's weight image (`am_fabric.mem` + `am_fabric.json`, or `cm_fabric.*`) to a timestamped run folder on Google Drive.
- Quantization is done by hand on the standard `nn.LSTM`: the fine-tune rounds the weights to the fabric's fixed-point grid every step. No quantization library.
- The weight image's layout and number formats are a contract with `hardware/` and `runtime/`: `shared/specs/weight_image.md`. `lstm/export.py` and that spec change together.
- Stack: PyTorch, torchaudio transforms, soundfile for FLAC I/O, jiwer.
- Keep it lean: build the one path the notebook runs. No fallbacks, no options nothing uses, no code for stages that haven't started.
- The feature pipeline here is the reference the runtime numpy code must bit-match.

### 2. `hardware/` (hardware design + build + flash)

The LSTM accelerator, written by hand in RTL and built into a bitstream with Vivado.

- RTL lives in-repo under `hardware/rtl/`. Hand-written, modelled on the paper's LSTM tile: `pe_unit` (8b x 6b MAC, 24b accumulator), `pe_array`, `pe_buffer` (i/f/o/c gate results), `lstm_epu`, `weight_bram` (packed rows, 6b weights), `sigmoid_lut` / `tanh_lut`, `fsm_controller`, `output_tile`, `sr_accelerator_top`. Several files are still empty stubs. Testbenches in `hardware/testbenches/`.
- The fabric's arithmetic is the reference. The bitstream must match an integer model of that arithmetic bit-for-bit (gate V3 below). The formats are in `shared/specs/weight_image.md` ("Activations and cell"); a numpy model of them was used to choose them but is not in the repo yet, and there are no golden vectors from it.
- Build machine: Vivado (Linux or Windows), ~32 GB RAM, 100+ GB disk. Never on Colab, never on the board. Build outputs (`.bit`, `.xsa`, `.jou`, `.log`, `.Xil/`) are gitignored.
- Build scripts: `hardware/vivado/` (`create_project.tcl` makes the block design, `build_bitstream.tcl` the `.bit` + `.hwh`). The block design is the Zynq PS, an AXI DMA and `sr_accelerator_axi`; steps and board loading in its README.
- Weight loading: the weights are written in at startup, not baked into the bitstream. They need UltraRAM (the AM alone is 8.7 Mb at 6 bits, more than all the block RAM), and UltraRAM on this chip powers up as zeros with no bitstream init. After `Overlay()`, the ARM streams the weight images in over AXI-DMA. Swapping checkpoints needs no rebuild. The layout the memory and the controller have to follow is `shared/specs/weight_image.md`; the UltraRAM memory and the loader are not written yet.

### 3. `runtime/` (SoM Linux program)

The live demo on the KV260 ARM cores under Ubuntu + Kria-PYNQ. Real-time processing is the term 2 target (see Roadmap). Written so far: the `stt-runtime` package in `runtime/src/runtime/` does the term 1 job, audio files to text with both LSTMs on the fabric (`transcribe.py`, board only). It extracts the features in numpy (`features.py`, held to training's by `shared/golden/features/`), repacks the weight images into the RTL's four memories (`weights.py`), drives the fabric over AXI-Lite and AXI-DMA (`fabric.py`, board only: weight load, AM frames, char-LM steps between context slots), and puts the two LSTMs behind the decoder's interfaces (`models.py`: the char LM's states are context slots, freed when the search drops them). The decoder (the C++ beam search with the char-LM and the word LM, `shared.decode.beam_cpp`) and the vocab are in `shared/`, a path dependency, and training runs the same code on Colab with the models in torch. `runtime/checks/` keeps the scripts that hold the fabric to the integer model: the integer model that is the board's bit-exact reference, the pipeline on the CPU from the weight images, and the board checks against it (results in its README).

Deliberately absent on the board: PyTorch, any RNN math in software. The ARM only sees feature frames going in and per-frame probability vectors coming out.

## Hardware (confirmed)

Board and chip facts below were checked against the AMD K26 product brief and the reference paper PDF on 2026-09-12. DSP/LUT/BRAM/URAM counts come from the DS987 datasheet (checked 2026-07-03).

**Target: Kria KV260 starter kit** (~$284). Three nested parts: KV260 carrier board -> K26 SOM -> XCK26 chip (Zynq UltraScale+ MPSoC, 16 nm).

| Resource | Spec | Our use |
|---|---|---|
| PS: application CPU | Quad-core 64-bit Arm Cortex-A53 (up to 1.33 GHz) | Linux, features, beam search, web server |
| PS: real-time CPU | Dual-core Arm Cortex-R5F | Unused; bare-metal stretch landing spot |
| PS: GPU | Mali-400 MP2 | Irrelevant |
| PL: logic | 256K system logic cells (~117K LUT / ~234K FF) | State machines, DMA plumbing, activations |
| PL: DSP slices | 1,248 | MAC array (paper used 512 PEs) |
| PL: on-chip SRAM | 26.6 Mb (144 BRAM + 64 URAM blocks) | All weights resident on-chip (~8.8 Mb for the paper's small model at 6 bits) |
| Memory | 4 GB 64-bit DDR4, 16 GB eMMC, QSPI boot flash | Word-LM ARPA lives in DDR4 |
| Carrier I/O | 4x USB 2.0/3.0, 1 GbE, DisplayPort/HDMI, microSD, 12 V jack | USB mic (no analog audio in), ethernet to the browser |

**Flash and boot path.** Boot firmware (FSBL, PMU firmware, U-Boot) lives in QSPI on the SOM itself. The microSD carries Ubuntu 22.04 for Kria; Kria-PYNQ is installed on top (`sudo bash install.sh -b KV260`, JupyterLab on port 9090). The fabric is programmed from Linux, not over JTAG: `pynq.Overlay("design.bit")` calls the kernel FPGA Manager. PYNQ needs the `.bit` and the matching `.hwh` together, always scp both. AMD's `xmutil` is the alternative loader. PYNQ needs `XILINX_XRT` set and the venv's `bin` on `PATH` (for its working `xclbinutil`), which only login shells get; the board's PYNQ venv now sets both itself through a `.pth` file, so `sudo` and plain SSH work too (see `runtime/README.md`, "Board setup").

**Day-to-day loop:** build on the Linux box -> scp `.bit` + `.hwh` (and the runs' `am_fabric.*` and `cm_fabric.*`) to the board -> ssh or Jupyter -> `Overlay()` -> stream the weight images in over AXI-DMA -> stream frames -> read probabilities -> decode on ARM.

**Reference paper hardware, for comparison** (from the PDF): Xilinx XC7Z045 on a ZC706, 2.18 MB on-chip memory, 512 PEs (two arrays of 256) at 100 MHz, ARM at 800 MHz running the N-best search. 6-bit weights, 8-bit signals, 16-bit LSTM cells. Peephole LSTM. The FPGA ran the small model (3x256 AM, 2x256 char-LM, 6-bit weights, beam 128) at 9.24 W and 4.12x real time, scoring 14.02% WER / 6.02% CER on WSJ eval92. That is this project's target. The headline 8.79% WER / 3.90% CER is the large model (4x512 AM, 2x512 char-LM, 15.1M params) in floating point on a GPU; at ~90 Mb of 6-bit weights it doesn't fit the KV260's 26.6 Mb on-chip either. Power will not be apples-to-apples (28 nm vs 16 nm); frame it as a reproduction on a current platform.

## Cross-vertical contracts (why this is one repo)

The verification gates are bit-exact contracts that cross folder boundaries. Keep them in `shared/` and treat any change there as a breaking change for all three verticals.

- **Features:** 16 kHz mono, 25 ms Hamming window, 10 ms hop, 40 log-mel + energy + delta + double-delta = 123 dims, normalized on training-set statistics, quantized to int8 at the fabric boundary. 100 frames/s. Pin the exact CMVN recipe in `shared/specs/` before anything downstream bakes it in.
- **Vocabulary:** provisional 30 symbols (26 letters, space, apostrophe, end-of-sentence, CTC blank at index 0; LibriSpeech has no other punctuation), in `shared/src/shared/vocab.py`. Fixed integer mapping once frozen; changing it invalidates every trained artifact.
- **Quantization:** 6-bit weights, 8-bit activations, 16-bit cell state. The weight, bias, input, hidden-state, cell, activation-table and score formats are in `shared/specs/weight_image.md`.
- **Weight images:** `am_fabric.mem` + `am_fabric.json` and `cm_fabric.mem` + `cm_fabric.json`, written by training, loaded by the runtime, read by the RTL. One format for both models, in `shared/specs/weight_image.md` (provisional until the RTL that reads it exists).
- **Fabric interface:** 123 x int8 in per frame, one int8 per vocab symbol out per frame, over AXI-DMA. Char-LM control (char + context id) over MMIO. The registers and stream formats are in `shared/specs/fabric_interface.md` (provisional).
- **Golden vectors:** audio -> features, and the outputs of the integer model of the fabric's arithmetic. The board must match the integer model bit-for-bit. The features' golden case (`shared/golden/features/`) holds the runtime's numpy features to training's: one real clip, features within 1e-4, int8 frames equal except at rounding ties; regenerate it with `python -m training.features.golden` after changing the features. The decoder's golden case (`shared/golden/decode/`) pins the beam search's output, so the board can show it decodes the same as the PC: same N-best, same scores.

Gates: V1 greedy CER during float training; V2 CER/WER holds after quantization; V3 board == the integer model, bit-for-bit; V4 end-to-end WER through the board; V5 sustained real-time factor >= 1 and mic-to-screen latency in budget. No power or latency number is reported until V3 passes.

## Git workflow

- **Always create worktrees from `main`.** Never from another feature branch, and never from whatever branch happens to be checked out. Fetch first so `main` is current:
  `git fetch origin && git worktree add ../stt-<name> -b feat/<name> origin/main`
- `main` is the integration branch. Rebase or merge `main` in before opening a PR.
- Before opening a PR, lint and tests must pass in the affected vertical (e.g. `cd training`): `uv run ruff check .` and `uv run pytest` (with `UV_PROJECT_ENVIRONMENT` set — see Environments). CI (`.github/workflows/ci.yml`) runs them on every PR to `main` and on pushes to `main`, for each vertical the change touches. `training` is a required check; it reports as skipped (which counts as passing) when a PR doesn't touch `training/`.
- Branch names: `feat/<thing>`, `fix/<thing>`. One vertical per branch where possible.
- Commit messages follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/#specification): `<type>(<scope>): <description>`, imperative, lowercase, no trailing period. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `build`, `ci`, `chore`. Scope is the vertical or shared area it touches: `training`, `hardware`, `runtime`, `shared`; omit it for repo-wide changes. Anything that changes a contract in `shared/` is a breaking change: add `!` after the scope and a `BREAKING CHANGE:` footer saying which artifacts it invalidates.
- Never commit data, checkpoints, ARPA files, bitstreams, or venvs. `.gitignore` covers them; if you add a new artifact type, add it there.
- Do not commit or push unless asked.

## Environments

- Each vertical is its own **independent uv project** — its own `pyproject.toml`, `.python-version`, `uv.lock`, and venv — because the verticals run on different machines, hardware, and even Python versions. This is deliberately *not* a uv workspace (a workspace shares one lockfile / venv / Python version across members, which is the opposite of what we want). Nothing builds all three at once.
- `training/`, `shared/` and `runtime/` are the Python projects: src layout (package under `<project>/src/<project>/`, `import training.data...`, `from shared import vocab`), hatchling backend, with ruff + pytest config and a `dev` dependency group (ruff, pytest) in each `pyproject.toml`. `training/` is pinned to Python 3.12.0, `shared/` and `runtime/` to 3.10 (the board's Ubuntu 22.04), so their CI jobs are what check the decoder and the runtime on the board's Python. Training depends on `stt-shared` as an editable path dependency (`[tool.uv.sources]`), and the runtime will too. `hardware/` is Verilog, no Python. torch and torchaudio are intentionally not locked (Colab preinstalls them; locally, `uv pip install torch torchaudio` to run the AM tests), so `uv sync` stays fast.
- The C++ beam search is built in place, not installed: `shared/cpp/build.sh <kenlm source dir>` compiles it, with KenLM's query code, into `shared/src/shared/decode/` (g++, zlib and pybind11; Linux only, like KenLM). `decode.ipynb` builds it on Colab, CI before `shared`'s tests; its tests skip where it isn't built.
- KenLM (the word LM) is `shared`'s `wlm` extra, which training's `wlm` extra pulls in: `uv sync --extra wlm`. It has no wheels and builds from source. uv-managed Pythons are built with clang and pass a clang-only flag, so build it with `CC=clang CXX=clang++` (CI does). It doesn't build on Windows; there, plain `uv sync` works and the tests that need it skip.
- Venvs must live outside OneDrive (OneDrive evicts package files and corrupts in-folder venvs). This repo is inside OneDrive, so before running any uv command point uv at an external venv by setting `UV_PROJECT_ENVIRONMENT` to an absolute path outside OneDrive (one per vertical) — uv's default in-folder `./.venv` must not be used. Building from the OneDrive-hosted source is fine; only the installed venv needs to sit elsewhere.
- Dev loop (run inside the vertical, e.g. `cd training`, with `UV_PROJECT_ENVIRONMENT` set): `uv sync` creates/updates the venv and installs the `dev` group; `uv run ruff check .` lints (notebooks included), `uv run ruff format` formats, `uv run pytest` runs that vertical's `tests/`. Commit each vertical's `uv.lock`.
- Colab: `!git clone` (public, no auth), then `pip install -e ./shared -e ./training` in one command (editable installs; together so training's `stt-shared` dependency resolves to the checkout, since it isn't on PyPI). An editable install registers the package via a `.pth` file that Python only reads at interpreter start, so in the same kernel you must also put `<repo>/shared/src` and `<repo>/training/src` on `sys.path` (or restart the runtime) before the imports resolve. The notebooks do this.

## Current state (2026-10-03)

- **Decided: hand RTL is the bitstream path.** There is no model compiler in the flow. Training hands the hardware a weight image, and the bit-exact reference for the board is our own integer model.
- `training/`: download, features, vocab, one shared LSTM pipeline (network, training loop, 6-bit weight fine-tune, weight-image export) with the AM and the char-LM on top of it, run from `am_training.ipynb` and `cm_training.ipynb` on Colab (T4). The char-LM's first Colab run reached 1.607 dev bits per character in float, and 1.874 after the fine-tune at the AM's weight steps, which clip 46% of its weights, so each model now sets its own steps (`lstm_frac`, `proj_frac`). The fine-tune at the CM's steps has not been run yet. The first full float AM run reached 0.20 greedy dev CER and was still improving (constant learning rate, 20 epochs). The AM tests skip on CI because torch isn't a locked dependency, so CI only covers vocab, download and notebook structure.
- `hardware/`: every RTL module has content, including `lstm_tile`, `output_tile`, `fsm_controller` and `sr_accelerator_top`. Each has a self-checking testbench in `hardware/testbenches/` (the controller and top share `tb_sr_accelerator`, which checks every job against a software model of the memory map), run in Vivado's simulator. In line with the weight image spec: 24-bit biases, no peepholes (a standard LSTM, as `nn.LSTM`), and layer 0's x-phase shifted left by 7 - `x_frac` (2 for the AM, 7 for the CM; the shift is applied once to the input before the PEs, which take 16-bit data). The weight memory keeps its first 4096 rows in UltraRAM and the rest in block RAM. Not yet: the memory layout (weights, biases, output weights and output biases are separate memories, 4402 weight rows for both models; the spec has bias rows inline and one image per model), and the output layer (its own 30 PEs and memory, not the first 30 of array 0). The fixed-point slices follow the spec's "Activations and cell": each gate accumulator is rounded and saturated per model into a 9-bit index for 512-entry sigmoid/tanh tables, the cell is 16-bit at 2^-11, h is the rounded high byte, scores are int8 at 2^-2 (`round_sat` does every rescale; the controller's `lm` picks the model's shift). `sr_accelerator_axi` wraps the accelerator for the PS (AXI-Lite registers, an AXI-Stream loader with one target per memory, scores out on AXI-Stream), checked by `tb_sr_accelerator_axi` against the bare accelerator; until the RTL takes the spec's layout, the ARM repacks each image into those memories. No block design or bitstream yet.
- `shared/`: the weight image spec (provisional), the vocab, the decoder and its golden case, and the features' golden case.
- Decoding: the beam search (char-LM + word LM fusion) is in `shared/`, with `decode.ipynb` to run the latest AM and CM runs in torch on the GPU (the AM on int8 features), tune the LM weights on dev-clean and report WER on test-clean. Not yet run on Colab with trained models, so no WER numbers and no tuned weights yet. The search runs as a C++ port (`shared/cpp/`) of the Python one in `beam.py`, which stays as the reference: same output, 0.14x real time at beam 128 on one A53 core against 0.96x for the Python.
- Not written yet, and needed before gate V3: golden vectors from the integer model of the fabric's arithmetic for the board to match.
- Open decisions: sign-off from the hardware side on the weight image's memory map; where the char-LM's rows go on-chip (the two images together are 4962 rows, more than one UltraRAM depth); GPU compute source; whether sysfs power telemetry is good enough for the report or an external meter is needed.
