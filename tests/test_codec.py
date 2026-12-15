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
