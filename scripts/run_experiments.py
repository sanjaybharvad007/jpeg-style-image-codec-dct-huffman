"""Run every experiment and write results/results.json.

    python3 scripts/run_experiments.py
"""
import io
import json
import pathlib
import sys
import time

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from codec import codec, images, metrics  # noqa: E402

QUALITIES = (5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95)


def ours(img, opt, info=None):
    data = codec.encode(img, opt, info)
    out = codec.reconstruct(codec.quantized(img, opt), img.shape[:2], opt)   # what decode() returns; a test and exp_check verify that
    return len(data), out


def pillow(img, quality, optimize=True, subsampling=2):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=quality, optimize=optimize, subsampling=subsampling)
    return len(buf.getvalue()), np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def point(img, size, out):
    return {"bytes": size, "bpp": 8 * size / (img.shape[0] * img.shape[1]), "psnr": metrics.psnr(img, out), "ssim": metrics.ssim(img, out)}


def exp_rate_distortion(imgs):
    out = {}
    for name, img in imgs.items():
        rows = []
        for q in QUALITIES:
            rows.append({"quality": q,
                         "ours": point(img, *ours(img, codec.Options(quality=q))),
                         "ours_444": point(img, *ours(img, codec.Options(quality=q, subsample=False))),
                         "ours_flat": point(img, *ours(img, codec.Options(quality=q, flat_table=True))),
                         "libjpeg": point(img, *pillow(img, q)),
                         "libjpeg_fixed_tables": point(img, *pillow(img, q, optimize=False))})
        out[name] = rows
        print("rd", name, flush=True)
    return out


def exp_ablation(imgs, quality=75):
    variants = {"full codec": codec.Options(quality=quality),
                "no DC prediction": codec.Options(quality=quality, predict_dc=False),
                "row order, not zigzag": codec.Options(quality=quality, zigzag=False),
                "colour at full resolution": codec.Options(quality=quality, subsample=False),
                "one step size for all frequencies": codec.Options(quality=quality, flat_table=True)}
    out = {}
    for name, img in imgs.items():
        rows, info = {}, {}
        for label, opt in variants.items():
            size, rec = ours(img, opt, info if label == "full codec" else None)
            rows[label] = point(img, size, rec)
        raw = img.shape[0] * img.shape[1] * 3
        out[name] = {"variants": rows, "raw_bytes": raw, "header_bytes": info["header_bytes"], "bits": info["bits"],
                     "entropy_bits": info["entropy_bits"], "symbols": info["symbols"], "longest_code": info["longest_code"],
                     "zero_fraction": info["zero_fraction"]}
    return out


def exp_check(imgs, quality=75):
    """Full decode of the real file, compared with the direct reconstruction,
    with timings beside libjpeg's."""
    out = {}
    for name, img in imgs.items():
        opt = codec.Options(quality=quality)
        t = time.perf_counter()
        data = codec.encode(img, opt)
        enc = time.perf_counter() - t
        t = time.perf_counter()
        dec_img = codec.decode(data)
        dec = time.perf_counter() - t
        direct = codec.reconstruct(codec.quantized(img, opt), img.shape[:2], opt)
        buf = io.BytesIO()
        t = time.perf_counter()
        Image.fromarray(img).save(buf, "JPEG", quality=quality, optimize=True)
        penc = time.perf_counter() - t
        t = time.perf_counter()
        np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        pdec = time.perf_counter() - t
        out[name] = {"shape": list(img.shape), "decode_equals_direct": bool(np.array_equal(dec_img, direct)),
                     "encode_s": enc, "decode_s": dec, "libjpeg_encode_s": penc, "libjpeg_decode_s": pdec}
        print("check", name, out[name]["decode_equals_direct"], flush=True)
    return out


def save_crops(imgs):
    """Side-by-side crops at low quality, for the README."""
    name = "coffee" if "coffee" in imgs else sorted(imgs)[0]
    img = imgs[name]
    y, x, s = img.shape[0] // 2 - 80, img.shape[1] // 2 - 120, 160
    panels, labels = [img], ["original"]
    for q in (5, 15, 50):
        size, rec = ours(img, codec.Options(quality=q))
        panels.append(rec)
        labels.append(f"quality {q}: {8 * size / (img.shape[0] * img.shape[1]):.2f} bits per pixel, {metrics.psnr(img, rec):.1f} dB")
    crop = [np.asarray(Image.fromarray(p[y:y + s, x:x + s + 80]).resize(((s + 80) * 2, s * 2), Image.NEAREST)) for p in panels]
    sheet = np.concatenate([np.concatenate(crop[:2], axis=1), np.concatenate(crop[2:], axis=1)], axis=0)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(ROOT / "results" / "figures" / "crops.png")
    return {"image": name, "labels": labels}


def main():
    imgs = images.load()
    if not imgs:
        raise SystemExit("no test images installed (scikit-learn or scikit-image)")
    results = {"images": {n: list(i.shape) for n, i in imgs.items()},
               "rate_distortion": exp_rate_distortion(imgs), "ablation": exp_ablation(imgs),
               "check": exp_check(imgs), "crops": save_crops(imgs)}
    (ROOT / "results" / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
