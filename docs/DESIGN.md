# Design

## File format

All integers are big-endian.

```
magic      4 bytes   "JSC1"
width      u16
height     u16
quality    u8        1..100
flags      u8        bit 0: colour at half resolution
                     bit 1: flat quantization table
                     bit 2: row order instead of zigzag
                     bit 3: no DC prediction
4 tables   luma DC, luma AC, chroma DC, chroma AC; each:
             count  u16
             count pairs of (symbol u8, code length u8)
3 planes   Y, Cb, Cr; each:
             length u32
             that many bytes of bit stream, zero-padded to a byte
```

Quantization tables are not stored: they follow from the quality and the flat-table flag.

Each plane is its own bit stream. JPEG interleaves the planes block by block so a decoder can show the picture as it arrives; that matters for a network format and not here.

## Canonical Huffman codes

Only code lengths are stored. Both sides sort symbols by (length, symbol) and hand out consecutive codes, shifting left when the length grows. The decoder builds a map from (length, code) to symbol and reads one bit at a time until it has a match.
