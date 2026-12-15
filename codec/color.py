"""Colour: RGB to luma and two colour-difference planes, and chroma at half
resolution. The eye resolves brightness far better than colour, so the two
colour planes can be stored with a quarter of the samples."""
import numpy as np


def rgb_to_ycbcr(rgb):
    """[h, w, 3] uint8 -> three float planes in 0..255 (JFIF / BT.601)."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y, cb, cr):
    cb, cr = cb - 128, cr - 128
    rgb = np.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def pad(plane, multiple):
    """Extend a plane to a multiple of `multiple` by repeating edge pixels."""
    h, w = plane.shape
    return np.pad(plane, ((0, -h % multiple), (0, -w % multiple)), mode="edge")


def downsample(plane):
    """Halve both dimensions by averaging 2x2 blocks (dimensions must be even)."""
    h, w = plane.shape
    return plane.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def upsample(plane):
    """Double both dimensions by repeating each sample."""
    return plane.repeat(2, axis=0).repeat(2, axis=1)
