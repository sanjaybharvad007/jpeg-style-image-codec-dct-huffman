"""Compress an image file with this codec, or decompress one.

    python3 scripts/compress.py photo.png photo.jsc --quality 60
    python3 scripts/compress.py photo.jsc back.png
"""
import argparse
import pathlib
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from codec import codec, metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("target")
ap.add_argument("--quality", type=int, default=75)
ap.add_argument("--full-colour", action="store_true", help="do not halve the colour resolution")
args = ap.parse_args()

if args.source.endswith(".jsc"):
    Image.fromarray(codec.decode(pathlib.Path(args.source).read_bytes())).save(args.target)
    print("wrote", args.target)
else:
    img = np.asarray(Image.open(args.source).convert("RGB"))
    data = codec.encode(img, codec.Options(quality=args.quality, subsample=not args.full_colour))
    pathlib.Path(args.target).write_bytes(data)
    out = codec.decode(data)
    print(f"{img.shape[1]}x{img.shape[0]}: {img.size:,} bytes raw -> {len(data):,} bytes "
          f"({img.size / len(data):.1f}x smaller, {8 * len(data) / (img.shape[0] * img.shape[1]):.2f} bits per pixel), PSNR {metrics.psnr(img, out):.1f} dB")
