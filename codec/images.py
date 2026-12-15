"""Test photographs that ship with scikit-learn and scikit-image. They are
loaded from those installed packages; none is stored in this repository."""
import numpy as np


def load():
    """Return {name: [h, w, 3] uint8}. Images that are not installed locally
    are skipped."""
    out = {}
    try:
        from sklearn.datasets import load_sample_images
        d = load_sample_images()
        for path, img in zip(d.filenames, d.images):
            out[path.replace("\\", "/").split("/")[-1].split(".")[0]] = np.asarray(img, np.uint8)
    except Exception:
        pass
    try:
        from skimage import data
        for name in ("coffee", "chelsea", "rocket"):
            try:
                img = np.asarray(getattr(data, name)(), np.uint8)
                if img.ndim == 3 and img.shape[2] == 3:
                    out[name] = img
            except Exception:
                continue
    except Exception:
        pass
    return out


def synthetic(size=96, seed=0):
    """A small image with a gradient, a sharp edge, texture and flat colour:
    one of each thing a codec finds easy or hard."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 3))
    img[..., 0] = 255 * x / size
    img[..., 1] = 255 * y / size
    img[..., 2] = 128 + 100 * np.sin(x / 5.0) * np.cos(y / 7.0)
    img[size // 3:size // 2, size // 4:3 * size // 4] = (250, 250, 250)
    img[2 * size // 3:, :size // 2] += rng.normal(0, 30, (size - 2 * size // 3, size // 2, 3))
    return np.clip(img, 0, 255).astype(np.uint8)
