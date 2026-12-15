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

## Symbols

DC: the symbol is the number of bits in the difference from the previous block's DC; that many raw bits follow.

AC: the symbol is `run × 16 + size`: how many zeros precede the value, and how many bits the value takes. Two special symbols: `0x00` means the rest of the block is zero, `0xF0` means sixteen zeros with no value. A block whose last coefficient is non-zero has no end marker.

Values: a positive value is written as is. A negative value `v` of size `s` is written as `v + 2^s − 1`, which always starts with a 0 bit, so the first bit distinguishes sign.

## Planes and padding

Luma is padded to a multiple of 8 by repeating edge pixels. Colour planes are first padded to even dimensions, averaged 2×2, then padded to a multiple of 8. The decoder crops back. Repeating edges (instead of padding with zeros) avoids a sharp artificial edge in the last block, which would cost bits.

Pixel values are shifted by −128 before the DCT so that the block average is centred on zero.

## The direct reconstruction shortcut

`codec.quantized` is the lossy half of the encoder and `codec.reconstruct` the lossy half of the decoder. `decode(encode(x))` must equal `reconstruct(quantized(x))` exactly, because the entropy coding between them is lossless. Tests assert this, the experiments check it once per image, and the sweeps then use the shortcut.
