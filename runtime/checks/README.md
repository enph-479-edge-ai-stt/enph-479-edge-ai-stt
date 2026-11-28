# runtime/checks/

The checks that hold the fabric to the integer model. They are scripts run from this folder on the board, not part of the `stt-runtime` package: the package does no RNN math in software, and `fixed.py` and `standin.py` are RNN math.

- `fixed.py`: the integer model, the AM and CM as the fabric's arithmetic computes them (`shared/specs/weight_image.md`), read straight from a weight image. The bit-exact reference for the board. It takes `lstm_frac` and `proj_frac` from the image's manifest.
- `standin.py`: the same models as float numpy LSTMs, what `decode.ipynb` runs in torch. `fixed.py`'s integer models share their interface.
- `bench.py`: the whole pipeline on the board's CPU from a pair of weight images (`--images DIR`), in float or with `--fabric` in integer arithmetic, on the first `--n` of the 500 test-clean utterances `decode.ipynb` evaluates on, with per-stage times. Its `--fabric` run is the reference the fabric's transcripts have to equal.
- `fork_test.py`: char LM forks on the fabric (SRC_BEAM, 256 slots). A hand-made fork tree plus random jobs over all 256 slots (`prep`, then `run` as root), every job's scores against the integer model.
- `fabric_decode.py`: the 500-clip check of `runtime.transcribe` (`run` as root from the FLACs, then `score` against a `bench.py --fabric` run): every transcript has to equal the integer run's.

## Results

| Date | Bitstream | AM | Check | Result |
|---|---|---|---|---|
| 2026-11-26 | 50 MHz | run 3 | `fabric_decode.py`, Python job loop | 500/500 equal, 20.32% WER, 0.753x real time |
| 2026-11-26 | 50 MHz | run 3 | `fabric_decode.py`, C++ job loop | 500/500 equal, 0.233x real time |
| 2026-11-26 | 50 MHz | run 4 | `fabric_decode.py` | 500/500 equal, 16.37% WER, 7.99% CER, 0.226x real time |
| 2026-11-27 | 100 MHz | run 3 image | `fork_test.py` | 2,010/2,010 jobs exact, 0.052 ms per job |
| 2026-11-27 | 100 MHz | run 4 | `fabric_decode.py` | 500/500 equal, 16.37% WER, 0.210x real time (CM 0.062 ms per step) |

The times include Python. At 100 MHz the search on the ARM is 59% of the total.

## Setup on the board

The checks' venv and data go in `~/stt-proto` (the scripts' default `--root`), no sudo needed. `fork_test.py run` and `fabric_decode.py run` run as root in PYNQ's venv instead, set up as in `runtime/README.md`.

```bash
mkdir -p ~/stt-proto/data && cd ~/stt-proto
git clone https://github.com/enph-479-edge-ai-stt/enph-479-edge-ai-stt.git repo
python3 -m venv venv && . venv/bin/activate
pip install numpy soundfile jiwer pybind11 kenlm==0.3.0   # kenlm builds from source, ~5 min
pip install -e "repo/shared[wlm]" -e repo/runtime
wget https://files.pythonhosted.org/packages/02/6e/f4e159cef39ea4ef2244b4aa32857d447d60a5d0ee269e1b1f8d3723c03e/kenlm-0.3.0.tar.gz
tar -xzf kenlm-0.3.0.tar.gz && repo/shared/cpp/build.sh kenlm-0.3.0   # the C++ search, ~2 min
```

Data, from OpenSLR's EU mirror (the main server ran at about 22 KB/s from campus on 2026-11-02, the mirror at 4.7 MB/s). The md5s are the ones in `training/src/training/data/librispeech.py`:

```bash
cd ~/stt-proto/data
wget https://openslr.elda.org/resources/12/test-clean.tar.gz https://openslr.elda.org/resources/11/3-gram.pruned.1e-7.arpa.gz
md5sum test-clean.tar.gz 3-gram.pruned.1e-7.arpa.gz   # 32fa31d2..., 9a0f1325...
tar -xzf test-clean.tar.gz && rm test-clean.tar.gz
wget https://openslr.elda.org/resources/11/3-gram.arpa.gz   # the unpruned trigram the decode runs use
```

The weight images (`am_fabric.*` and `cm_fabric.*`) come from a training run folder on Drive.

- **Memory:** the unpruned trigram (`3-gram.arpa.gz`) loads to about 1.8 GB and the board has 3.9 GB with no swap, so run only one of `bench.py` and `fabric_decode.py run` at a time. Two at once froze the board for over an hour on 2026-11-26 before the out-of-memory killer took one.
- Long runs go in tmux.
