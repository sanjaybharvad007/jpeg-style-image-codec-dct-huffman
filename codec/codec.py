"""Encoder and decoder, and the file format that joins them.

File layout (all integers big-endian):

    "JSC1"  width:u16  height:u16  quality:u8  flags:u8
    four Huffman tables (luma DC, luma AC, chroma DC, chroma AC), each:
        count:u16, then count pairs of (symbol:u8, code length:u8)
    three planes (Y, Cb, Cr), each:
        byte length:u32, then the bit stream

This is not a JPEG file. The compression pipeline is baseline JPEG's; the
container is this project's own.
"""
import struct
from dataclasses import dataclass

import numpy as np

from . import color, dct, entropy, quant

MAGIC = b"JSC1"


@dataclass(frozen=True)
class Options:
    quality: int = 75
    subsample: bool = True       # store colour at half resolution (4:2:0)
    flat_table: bool = False     # one step size for all frequencies
    zigzag: bool = True          # False: read coefficients row by row
    predict_dc: bool = True      # False: store each block average in full

    def flags(self):
        return self.subsample | self.flat_table << 1 | (not self.zigzag) << 2 | (not self.predict_dc) << 3

    @staticmethod
    def from_flags(quality, f):
        return Options(quality, bool(f & 1), bool(f & 2), not f & 4, not f & 8)

    def tables(self):
        if self.flat_table:
            q = quant.flat(self.quality)
            return q, q
        return quant.table(quant.LUMA, self.quality), quant.table(quant.CHROMA, self.quality)

    def order(self):
        return entropy.ZIGZAG if self.zigzag else entropy.ROW_ORDER


def _planes(rgb, opt):
    """RGB to the three planes that get coded, padded to whole blocks."""
    y, cb, cr = color.rgb_to_ycbcr(rgb)
    if opt.subsample:
        cb, cr = (color.downsample(color.pad(p, 2)) for p in (cb, cr))
    return [color.pad(p, 8) - 128.0 for p in (y, cb, cr)]


def quantized(rgb, opt):
    """The lossy half of the encoder: three arrays of quantized coefficients."""
    ql, qc = opt.tables()
    return [quant.quantize(dct.forward(dct.blocks(p)), q) for p, q in zip(_planes(rgb, opt), (ql, qc, qc))]


def reconstruct(levels, shape, opt):
    """The lossy half of the decoder: quantized coefficients back to RGB."""
    h, w = shape
    ql, qc = opt.tables()
    planes = [dct.unblocks(dct.inverse(quant.dequantize(lv, q))) + 128.0 for lv, q in zip(levels, (ql, qc, qc))]
    y = planes[0][:h, :w]
    if opt.subsample:
        cb, cr = (color.upsample(p)[:h, :w] for p in planes[1:])
    else:
        cb, cr = (p[:h, :w] for p in planes[1:])
    return color.ycbcr_to_rgb(y, cb, cr)
