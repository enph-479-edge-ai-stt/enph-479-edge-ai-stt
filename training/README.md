# training/

The offline pipeline (Python). Today it trains the acoustic model (AM) and the character model (CM) on Colab, fine-tunes each with 6-bit weights, and packs the result for the FPGA.

- `notebooks/am_training.ipynb`: the AM Colab launcher (download, CMVN, train, fine-tune with 6-bit weights, save both models, the logs and the FPGA weight image to Drive).
- `notebooks/cm_training.ipynb`: the CM Colab launcher (download, sample the LM text, train, fine-tune with 6-bit weights, save both models, the logs and the FPGA weight image to Drive).
- `src/training/data/librispeech.py`: LibriSpeech audio and LM-text download (wget, md5 check, extract). The archives are kept in a cache folder on Drive, `MyDrive/enph479-stt/data/`, so only the first session downloads from OpenSLR; later ones copy from Drive.
- `src/training/features/fbank.py`: 123-dim log-mel filterbank features and CMVN, with the spec's constants from `shared.features`. `features/golden.py` writes their golden case, `shared/golden/features/`, which the runtime's numpy port is held to: rerun it (`python -m training.features.golden`) after changing them.
- The 30-symbol character vocab (provisional) is `shared/src/shared/vocab.py`, since the runtime's decoder needs it too: `from shared import vocab`. `stt-shared` is a dependency of this project (`../shared`, installed editable by `uv sync` and by the notebooks).
- `src/training/lstm/`: everything the two models share. Both are a stack of LSTM layers with a linear output layer, so there is one of each of these:
  - `model.py`: the network (`LstmNet`), with the output layer both models end on.
  - `train.py`: the training loop (Adam, with the learning rate falling to 0 on one cosine over the run), including the fine-tune with the weights quantized (6 bits, on the FPGA's fixed-point grid; weights only).
  - `export.py`: packs a 6-bit model into the weight image the FPGA loads, `<name>_fabric.mem` (the weight memory's contents) and `<name>_fabric.json` (dimensions and input scale for the ARM). The layout is specified in `shared/specs/weight_image.md`. Also `save_run`, the one definition of what a run leaves on Drive: both checkpoints, both logs and the image.
- `src/training/am/`: what is the AM's own. Feature input with padding, the dataset and `load_data` (download, CMVN), the CTC loss, and the test loss and greedy CER logged after every epoch.
- `src/training/cm/`: what is the CM's own (the paper's char-LM). One-hot input with carried state, the EOS-joined text stream and `load_data` (download, sample the corpus), truncated-BPTT batching, bits per character and sampling.
- `src/training/decode/run.py`: the torch side of decoding, what the decode notebook uses: loading the checkpoints, AM log-probs over a test set from int8 features (as the fabric gets them), the CM in torch behind the search's interface, WER/CER and the grid search over the LM weights. The search and the word LM (OpenSLR's unpruned trigram, downloaded by `data/librispeech.py`) are in `shared/src/shared/decode/`, the code the board runs. The word LM needs the `wlm` extra (KenLM, built from source: `uv sync --extra wlm`, with `CC=clang CXX=clang++` under a uv-managed Python; not on Windows, where its tests skip).
- `notebooks/decode.ipynb`: the decode Colab launcher (load the latest AM and CM runs from Drive, tune the LM weights on dev-clean, report greedy / beam / + CM / + WLM / + both on test-clean, save the results to Drive).

A new LSTM model goes the same way: subclass `LstmNet`, hand `lstm.train.fit` its losses and its evaluation, and `export` works on it as is.

The later stages (activation and cell quantization, the integer reference model) haven't started.
