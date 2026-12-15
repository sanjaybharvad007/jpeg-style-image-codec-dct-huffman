"""Quantization: the step where information is thrown away.

Each coefficient is divided by a step size and rounded. The step sizes are
the standard JPEG tables (Annex K of the standard), which use large steps
for high frequencies the eye is least sensitive to, scaled by a quality
setting the way the Independent JPEG Group's library does it."""
import numpy as np

LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]])

CHROMA = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]])


def table(base, quality):
    """Scale a base table for a quality of 1 (worst) to 100 (best)."""
    quality = min(100, max(1, int(quality)))
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return np.clip((base * scale + 50) // 100, 1, 255)


def flat(quality):
    """One step size for every frequency, with the same average as the
    scaled luma table. Used to show what the perceptual table is for."""
    return np.full((8, 8), max(1, int(round(table(LUMA, quality).mean()))))


def quantize(coef, q):
    return np.round(coef / q).astype(np.int32)


def dequantize(levels, q):
    return levels * q.astype(np.float64)
