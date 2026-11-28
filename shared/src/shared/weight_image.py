"""The weight image's fixed constants (``specs/weight_image.md``).

Training's export writes images with them, the runtime repacks them for the fabric's
loader and its integer model reads them back, and ``hardware/rtl`` is built to them. Each
model's own scales (``x_frac``, ``lstm_frac``, ``proj_frac``) travel in the image's manifest.
"""

WEIGHT_BITS = 6  # signed: integers in [-31, 31]
BIAS_BITS = 24  # signed, at the scale of the accumulator it preloads
H_FRAC = 7  # a hidden state is its int8 * 2**-7

# The fabric has two arrays of PEs, so a layer takes two passes of two gates each. Per
# pass: the gate on PE array 0, then on PE array 1, as indices into nn.LSTM's stacking
# order (i, f, g, o). The RTL calls g "c".
PASSES = ((0, 1), (3, 2))
