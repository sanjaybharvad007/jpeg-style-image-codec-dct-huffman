import io

import numpy as np
import pytest
from PIL import Image
from scipy.fft import dctn

from codec import codec, color, dct, entropy, images, metrics, quant

IMG = images.synthetic(96)
ODD = images.synthetic(96)[:61, :83]   # not a multiple of 8, or of 2


def test_dct_matches_scipy_and_inverts():
    b = np.random.default_rng(0).normal(0, 50, (3, 4, 8, 8))
    c = dct.forward(b)
    assert np.allclose(c, dctn(b, axes=(-2, -1), norm="ortho"))
    assert np.allclose(dct.inverse(c), b)
    assert np.isclose((b ** 2).sum(), (c ** 2).sum())   # orthonormal: energy is preserved


def test_blocks_round_trip():
    p = np.arange(16 * 24, dtype=float).reshape(16, 24)
    b = dct.blocks(p)
    assert b.shape == (2, 3, 8, 8) and np.array_equal(b[1, 2], p[8:, 16:]) and np.array_equal(dct.unblocks(b), p)


def test_colour_round_trip_and_resampling():
    rgb = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.abs(color.ycbcr_to_rgb(*color.rgb_to_ycbcr(rgb)).astype(int) - rgb).max() <= 1
    y, cb, cr = color.rgb_to_ycbcr(np.full((4, 4, 3), 77, np.uint8))
    assert np.allclose(y, 77) and np.allclose(cb, 128) and np.allclose(cr, 128)   # grey has no colour
    p = np.arange(12.0).reshape(3, 4)
    assert color.pad(p, 8).shape == (8, 8) and color.pad(p, 8)[7, 7] == p[2, 3]
    assert np.array_equal(color.downsample(color.upsample(p)), p)


def test_quality_scaling_matches_the_reference_library():
    assert np.array_equal(quant.table(quant.LUMA, 50), quant.LUMA)
    assert quant.table(quant.LUMA, 100).max() == 1
    assert quant.table(quant.LUMA, 75)[0, 0] == 8 and quant.table(quant.LUMA, 10)[0, 0] == 80
    img = Image.fromarray(IMG)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    ref = Image.open(io.BytesIO(buf.getvalue())).quantization   # tables Pillow wrote, in zigzag order
    assert np.array_equal(np.array(ref[0]), quant.table(quant.LUMA, 75).ravel()[entropy.ZIGZAG]) or \
        np.array_equal(np.array(ref[0]).reshape(8, 8), quant.table(quant.LUMA, 75))
    assert sorted(ref[1]) == sorted(quant.table(quant.CHROMA, 75).ravel().tolist())
