"""
Controlled test for the window_fraction CUDA kernel.

Builds a small, fully-known padded array, computes the expected fraction
with a brute-force Python loop, and compares it cell-by-cell against the
GPU kernel's output. Any mismatch is printed with full detail.
"""

import numpy as np
import cupy as cp
from overlapping_v1 import check_fraction_gpu, BLOCK, HALF

# ── Build a small known padded array ────────────────────────────────────────
# out_h = out_w = 5, HALF = 2  →  padded shape = (9, 9)
out_h, out_w = 5, 5

rng = np.random.default_rng(42)
padded_np = rng.integers(0, 2, size=(out_h + 2*HALF, out_w + 2*HALF)).astype(np.uint8)

print("Padded array (1 = forest, 0 = non-forest):")
print(padded_np)
print()

# ── Brute-force reference (pure Python/NumPy, no GPU) ───────────────────────
expected = np.zeros((out_h, out_w), dtype=np.float32)
for i in range(out_h):
    for j in range(out_w):
        window = padded_np[i:i+BLOCK, j:j+BLOCK]
        expected[i, j] = (window == 1).sum() / (BLOCK * BLOCK)

print("Expected fraction (brute-force reference):")
print(np.round(expected, 3))
print()

# ── GPU kernel result ────────────────────────────────────────────────────────
padded_gpu = cp.asarray(padded_np)
result_gpu = check_fraction_gpu(padded_gpu, out_h, out_w)
result_np = cp.asnumpy(result_gpu)

print("GPU kernel result:")
print(np.round(result_np, 3))
print()

# ── Compare ───────────────────────────────────────────────────────────────────
mismatch = ~np.isclose(expected, result_np, atol=1e-5)
if mismatch.any():
    print(f"MISMATCH at {mismatch.sum()} position(s):")
    for i, j in zip(*np.where(mismatch)):
        print(f"  ({i},{j}): expected={expected[i,j]:.3f}  got={result_np[i,j]:.3f}")
else:
    print("All values match — kernel is correct on this test case.")