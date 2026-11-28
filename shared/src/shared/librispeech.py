"""LibriSpeech's utterance lists, and the test sample every decode is scored on.

Training lists the subsets it trains and decodes on; the board's checks list test-clean to
decode the same 500 clips ``decode.ipynb`` does, which only works if both list and sample
them the same way.
"""

from __future__ import annotations

import random
from pathlib import Path

Utterance = tuple[Path, str]

DEV_CLEAN_UTTS = 2703
TUNE_UTTS = 100
EVAL_UTTS = 500


def list_utterances(subset_dir: str | Path) -> list[Utterance]:
    """(flac path, transcript) for every utterance in a LibriSpeech subset dir, sorted."""
    items: list[Utterance] = []
    for trans in sorted(Path(subset_dir).glob("*/*/*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt_id, _, text = line.partition(" ")
            items.append((trans.parent / f"{utt_id}.flac", text))
    return items


def decode_split(
    n_dev: int, test: list[Utterance], tune: int = TUNE_UTTS, n_eval: int | None = EVAL_UTTS
) -> tuple[list[int], list[Utterance]]:
    """The dev-clean indices the LM weights are tuned on and the test-clean utterances scored.

    Drawn from one ``Random(0)``, the tuning indices first, so the board reproduces
    ``decode.ipynb``'s 500 clips from test-clean alone: ``decode_split(DEV_CLEAN_UTTS, test)``.
    ``n_eval=None`` scores all of ``test``.
    """
    rng = random.Random(0)
    tune_idx = rng.sample(range(n_dev), tune)
    return tune_idx, test if n_eval is None else rng.sample(test, n_eval)
