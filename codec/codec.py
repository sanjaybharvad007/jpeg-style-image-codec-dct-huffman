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


def encode(rgb, opt=Options(), info=None):
    """Compress an [h, w, 3] uint8 image to bytes. If `info` is a dict it is
    filled with where the bits went."""
    h, w = rgb.shape[:2]
    levels = quantized(rgb, opt)
    streams = [entropy.symbols(lv.reshape(-1, 8, 8), opt.order(), opt.predict_dc) for lv in levels]
    freq = [{}, {}, {}, {}]   # luma DC, luma AC, chroma DC, chroma AC
    for i, (dc, ac) in enumerate(streams):
        for table, stream in ((freq[0 if i == 0 else 2], dc), (freq[1 if i == 0 else 3], ac)):
            for sym, _, _ in stream:
                table[sym] = table.get(sym, 0) + 1
    lengths = [entropy.code_lengths(f) for f in freq]
    codes = [entropy.canonical(l) for l in lengths]
    out = [MAGIC, struct.pack(">HHBB", w, h, opt.quality, opt.flags())]
    for l in lengths:
        out.append(struct.pack(">H", len(l)))
        out.append(bytes(x for sym, n in sorted(l.items()) for x in (sym, n)))
    header = sum(len(p) for p in out)
    plane_bytes = []
    for i, (dc, ac) in enumerate(streams):
        bw = entropy.BitWriter()
        entropy.write_stream(bw, dc, ac, codes[0 if i == 0 else 2], codes[1 if i == 0 else 3])
        data = bw.to_bytes()
        plane_bytes.append(len(data))
        out += [struct.pack(">I", len(data)), data]
    if info is not None:
        dc_l, ac_l = streams[0]
        dc_c = streams[1][0] + streams[2][0]
        ac_c = streams[1][1] + streams[2][1]
        bits = lambda stream, c: sum(c[s][1] + n for s, _, n in stream)
        info.update({
            "header_bytes": header + 12, "plane_bytes": plane_bytes,
            "bits": {"luma DC": bits(dc_l, codes[0]), "luma AC": bits(ac_l, codes[1]),
                     "chroma DC": bits(dc_c, codes[2]), "chroma AC": bits(ac_c, codes[3])},
            "entropy_bits": {"luma DC": entropy.entropy_bits(dc_l), "luma AC": entropy.entropy_bits(ac_l),
                             "chroma DC": entropy.entropy_bits(dc_c), "chroma AC": entropy.entropy_bits(ac_c)},
            "symbols": {"luma DC": len(dc_l), "luma AC": len(ac_l), "chroma DC": len(dc_c), "chroma AC": len(ac_c)},
            "longest_code": max(max(l.values()) for l in lengths),
            "zero_fraction": float(np.mean(np.concatenate([lv.ravel() for lv in levels]) == 0)),
        })
    return b"".join(out)


def decode(data):
    """Decompress bytes produced by encode back to an [h, w, 3] uint8 image."""
    if data[:4] != MAGIC:
        raise ValueError("not a JSC1 file")
    w, h, quality, flags = struct.unpack(">HHBB", data[4:10])
    opt = Options.from_flags(quality, flags)
    pos, tables = 10, []
    for _ in range(4):
        (count,) = struct.unpack(">H", data[pos:pos + 2])
        pairs = data[pos + 2:pos + 2 + 2 * count]
        pos += 2 + 2 * count
        codes = entropy.canonical({pairs[i]: pairs[i + 1] for i in range(0, len(pairs), 2)})
        tables.append({(n, code): sym for sym, (code, n) in codes.items()})
    ch, cw = (-(-h // 2), -(-w // 2)) if opt.subsample else (h, w)
    levels = []
    for i, (ph, pw) in enumerate(((h, w), (ch, cw), (ch, cw))):
        (size,) = struct.unpack(">I", data[pos:pos + 4])
        reader = entropy.BitReader(data[pos + 4:pos + 4 + size])
        pos += 4 + size
        bh, bw = -(-ph // 8), -(-pw // 8)
        blocks = entropy.read_blocks(reader, bh * bw, tables[0 if i == 0 else 2], tables[1 if i == 0 else 3], opt.order(), opt.predict_dc)
        levels.append(blocks.reshape(bh, bw, 8, 8))
    return reconstruct(levels, (h, w), opt)
