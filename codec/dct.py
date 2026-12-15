"""The 8x8 discrete cosine transform, written out as a matrix.

A block of pixels becomes 64 coefficients: how much of each of 64 cosine
patterns it contains. Smooth image content concentrates into the few
low-frequency coefficients, which is what makes the rest cheap to store."""
import numpy as np

N = 8


def _matrix():
    k = np.arange(N)[:, None]
    n = np.arange(N)[None, :]
    c = np.sqrt(2.0 / N) * np.cos((2 * n + 1) * k * np.pi / (2 * N))
    c[0] /= np.sqrt(2.0)
    return c


C = _matrix()   # orthonormal: C @ C.T is the identity


def blocks(plane):
    """[h, w] (multiples of 8) -> [h/8, w/8, 8, 8]."""
    h, w = plane.shape
    return plane.reshape(h // N, N, w // N, N).swapaxes(1, 2)


def unblocks(b):
    """Inverse of blocks."""
    bh, bw = b.shape[:2]
    return b.swapaxes(1, 2).reshape(bh * N, bw * N)


def forward(b):
    """2-D DCT of every 8x8 block: C . block . C^T."""
    return C @ b @ C.T


def inverse(coef):
    return C.T @ coef @ C
