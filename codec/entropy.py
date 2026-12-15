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


def code_lengths(freq):
    """Huffman code length of each symbol with a non-zero count."""
    heap = [(n, i, (s,)) for i, (s, n) in enumerate(sorted(freq.items())) if n > 0]
    if len(heap) == 1:
        return {heap[0][2][0]: 1}
    heapq.heapify(heap)
    length = {s: 0 for _, _, (s,) in heap}
    tie = len(heap)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        for s in a[2] + b[2]:
            length[s] += 1
        heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        tie += 1
    return length


def canonical(lengths):
    """Assign codes from lengths alone: shorter codes first, then by symbol.
    Only the lengths need to be stored for the decoder to rebuild the codes."""
    codes, code, prev = {}, 0, 0
    for sym, n in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        code <<= n - prev
        codes[sym] = (code, n)
        code += 1
        prev = n
    return codes


def entropy_bits(stream):
    """The fewest bits any symbol-by-symbol code could use for the symbols
    (Shannon entropy), plus the raw value bits."""
    syms = np.array([s for s, _, _ in stream])
    _, counts = np.unique(syms, return_counts=True)
    p = counts / counts.sum()
    return float(-(counts * np.log2(p)).sum()) + sum(n for _, _, n in stream)


class BitWriter:
    def __init__(self):
        self.parts, self.bits = [], 0

    def write(self, value, n):
        if n:
            self.parts.append(format(value, f"0{n}b"))
            self.bits += n

    def to_bytes(self):
        s = "".join(self.parts)
        s += "0" * (-len(s) % 8)
        return int(s, 2).to_bytes(len(s) // 8, "big") if s else b""


class BitReader:
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, np.uint8)).tolist()
        self.pos = 0

    def read(self, n):
        v = 0
        for b in self.bits[self.pos:self.pos + n]:
            v = v << 1 | b
        self.pos += n
        return v

    def symbol(self, table):
        """Read one Huffman symbol. `table` maps (length, code) to symbol."""
        code, n = 0, 0
        while True:
            code = code << 1 | self.bits[self.pos]
            self.pos += 1
            n += 1
            if (n, code) in table:
                return table[n, code]


def write_stream(w, dc, ac, dc_codes, ac_codes):
    """Interleave the two streams block by block, as the decoder reads them."""
    it = iter(ac)
    for sym, bits, n in dc:
        w.write(*dc_codes[sym])
        w.write(bits, n)
        count = 1
        while count < 64:
            sym, bits, n = next(it)
            w.write(*ac_codes[sym])
            w.write(bits, n)
            if sym == EOB:
                break
            count += (sym >> 4) + 1


def read_blocks(r, n_blocks, dc_table, ac_table, order=ZIGZAG, predict_dc=True):
    """Decode n_blocks blocks to [n_blocks, 8, 8] quantized coefficients."""
    out = np.zeros((n_blocks, 64), np.int32)
    prev = 0
    for b in range(n_blocks):
        s = r.symbol(dc_table)
        d = value_from_bits(r.read(s), s)
        prev = prev + d if predict_dc else d
        block = [0] * 64
        block[0] = prev
        i = 1
        while i < 64:
            sym = r.symbol(ac_table)
            if sym == EOB:
                break
            run, s = sym >> 4, sym & 15
            i += run
            if sym != ZRL:
                block[i] = value_from_bits(r.read(s), s)
            i += 1
        out[b, order] = block
    return out.reshape(n_blocks, 8, 8)
