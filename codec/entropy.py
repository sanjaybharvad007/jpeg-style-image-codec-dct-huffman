"""Lossless coding of quantized coefficients, as baseline JPEG does it.

Each 8x8 block is read in zigzag order, low frequencies first, so the many
zeros at high frequencies come last. The first coefficient (DC, the block
average) is stored as the difference from the previous block's. The other
63 (AC) are stored as runs: "this many zeros, then this value". Each such
event becomes one symbol, and symbols get Huffman codes built from how often
they occur in this image.

A symbol says how many bits the value needs (its size category); the value
itself follows as that many raw bits.
"""
import heapq

import numpy as np

EOB, ZRL = 0x00, 0xF0   # end of block; a run of 16 zeros


def _zigzag():
    order = sorted(((r, c) for r in range(8) for c in range(8)),
                   key=lambda p: (p[0] + p[1], p[0] if (p[0] + p[1]) % 2 else p[1]))
    return np.array([r * 8 + c for r, c in order])


ZIGZAG = _zigzag()
ROW_ORDER = np.arange(64)


def size_of(v):
    """Bits needed for |v|: 0 for 0, 1 for +-1, 2 for +-2..3, and so on."""
    return int(abs(int(v))).bit_length()


def value_bits(v, size):
    """A value as `size` raw bits: positives as they are, negatives offset
    so that the leading bit is 0."""
    return v if v >= 0 else v + (1 << size) - 1


def value_from_bits(bits, size):
    return bits if size == 0 or bits >> (size - 1) else bits - (1 << size) + 1


def symbols(levels, order=ZIGZAG, predict_dc=True):
    """Turn [blocks, 8, 8] quantized coefficients into two streams of
    (symbol, extra bits, extra bit count): one for DC, one for AC."""
    flat = levels.reshape(-1, 64)[:, order]
    dc, ac, prev = [], [], 0
    for block in flat.tolist():
        d = block[0] - prev if predict_dc else block[0]
        prev = block[0]
        s = size_of(d)
        dc.append((s, value_bits(d, s), s))
        run, last = 0, 0
        for i in range(63, 0, -1):
            if block[i]:
                last = i
                break
        for v in block[1:last + 1]:
            if v == 0:
                run += 1
                continue
            while run > 15:
                ac.append((ZRL, 0, 0))
                run -= 16
            s = size_of(v)
            ac.append((run << 4 | s, value_bits(v, s), s))
            run = 0
        if last < 63:
            ac.append((EOB, 0, 0))
    return dc, ac
