"""The weight image's fixed constants and row layout (``specs/weight_image.md``).

Training's export writes images with them, the runtime repacks them for the fabric's
loader and its integer model reads them back, and ``hardware/rtl`` is built to them. Each
model's own scales (``x_frac``, ``lstm_frac``, ``proj_frac``) travel in the image's manifest.
"""

from __future__ import annotations

from dataclasses import dataclass

WEIGHT_BITS = 6  # signed: integers in [-31, 31]
BIAS_BITS = 24  # signed, at the scale of the accumulator it preloads
H_FRAC = 7  # a hidden state is its int8 * 2**-7
BIAS_ROWS = BIAS_BITS // WEIGHT_BITS  # a pass's biases fill 4 rows of the weight width

# The fabric has two arrays of PEs, so a layer takes two passes of two gates each. Per
# pass: the gate on PE array 0, then on PE array 1, as indices into nn.LSTM's stacking
# order (i, f, g, o). The RTL calls g "c".
PASSES = ((0, 1), (3, 2))


@dataclass(frozen=True)
class Pass:
    """One pass's rows in an image: ``BIAS_ROWS`` bias rows, then one weight row per input."""

    layer: int  # the LSTM layer, or ``n_layers`` for the output layer
    gates: tuple[int, int] | None  # its ``PASSES`` entry, None for the output layer
    row: int  # the first bias row
    n_x: int  # an LSTM pass's inputs from below (its h inputs follow); 0 for the output layer
    n_inputs: int  # weight rows: n_x + hidden for an LSTM pass, hidden for the output layer

    @property
    def weight_row(self) -> int:
        """The first weight row."""
        return self.row + BIAS_ROWS

    @property
    def end(self) -> int:
        """The row after its last."""
        return self.weight_row + self.n_inputs


def passes(manifest: dict) -> list[Pass]:
    """Every pass of a model with ``manifest``'s dimensions, in image order."""
    hidden, out, row = manifest["n_hidden"], [], 0
    for layer in range(manifest["n_layers"]):
        n_x = manifest["n_in"] if layer == 0 else hidden
        for gates in PASSES:
            out.append(Pass(layer, gates, row, n_x, n_x + hidden))
            row = out[-1].end
    out.append(Pass(manifest["n_layers"], None, row, 0, hidden))
    return out


def image_rows(manifest: dict) -> int:
    """The rows of a model's image."""
    return passes(manifest)[-1].end
