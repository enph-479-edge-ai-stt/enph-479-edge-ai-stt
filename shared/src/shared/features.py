"""The feature spec: constants training's extraction and the board's numpy port both use.

Per 10 ms frame, a 400-sample Hamming window zero-padded to 512 -> |FFT|^2 -> 40 mel
filters -> log, plus one log-energy = 41 static, then deltas and double-deltas = 123.
``training/features/fbank.py`` computes it in torch, ``runtime/features.py`` in numpy, and
``golden/features/`` holds the two together. Provisional: changing any of these invalidates
every trained AM.
"""

SAMPLE_RATE = 16_000
N_FFT = 512
WIN_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms -> 100 frames/s
N_MELS = 40
LOG_EPS = 1e-10
DELTA_WIN = 5  # +-2 frames

FEATURE_DIM = (N_MELS + 1) * 3  # 123: the AM's input size
