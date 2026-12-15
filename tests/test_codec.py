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


def test_blocks_round_trip():
    p = np.arange(16 * 24, dtype=float).reshape(16, 24)
    b = dct.blocks(p)
    assert b.shape == (2, 3, 8, 8) and np.array_equal(b[1, 2], p[8:, 16:]) and np.array_equal(dct.unblocks(b), p)


def test_colour_round_trip_and_resampling():
    rgb = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert np.abs(color.ycbcr_to_rgb(*color.rgb_to_ycbcr(rgb)).astype(int) - rgb).max() <= 1
    y, cb, cr = color.rgb_to_ycbcr(np.full((4, 4, 3), 77, np.uint8))
    assert np.allclose(y, 77) and np.allclose(cb, 128) and np.allclose(cr, 128)   # grey has no colour
    p = np.arange(12.0).reshape(3, 4)
    assert color.pad(p, 8).shape == (8, 8) and color.pad(p, 8)[7, 7] == p[2, 3]
    assert np.array_equal(color.downsample(color.upsample(p)), p)


def test_quality_scaling_matches_the_reference_library():
    assert np.array_equal(quant.table(quant.LUMA, 50), quant.LUMA)
    assert quant.table(quant.LUMA, 100).max() == 1
    assert quant.table(quant.LUMA, 75)[0, 0] == 8 and quant.table(quant.LUMA, 10)[0, 0] == 80
    img = Image.fromarray(IMG)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=75)
    ref = Image.open(io.BytesIO(buf.getvalue())).quantization   # tables Pillow wrote, in zigzag order
    assert np.array_equal(np.array(ref[0]), quant.table(quant.LUMA, 75).ravel()[entropy.ZIGZAG]) or \
        np.array_equal(np.array(ref[0]).reshape(8, 8), quant.table(quant.LUMA, 75))
    assert sorted(ref[1]) == sorted(quant.table(quant.CHROMA, 75).ravel().tolist())


def test_zigzag_is_a_permutation_ordered_by_frequency():
    z = entropy.ZIGZAG
    assert sorted(z.tolist()) == list(range(64)) and z[:6].tolist() == [0, 1, 8, 16, 9, 2] and z[-1] == 63
    diag = [(i // 8) + (i % 8) for i in z]
    assert diag == sorted(diag)


def test_value_bits_round_trip():
    for v in list(range(-2047, 2048)):
        s = entropy.size_of(v)
        assert 0 <= entropy.value_bits(v, s) < max(1, 1 << s)
        assert entropy.value_from_bits(entropy.value_bits(v, s), s) == v
    assert [entropy.size_of(v) for v in (0, 1, -1, 2, 3, -3, 4, 255, -256)] == [0, 1, 1, 2, 2, 2, 3, 8, 9]


def test_huffman_codes_are_prefix_free_and_near_entropy():
    rng = np.random.default_rng(2)
    freq = {s: int(n) for s, n in enumerate(rng.zipf(1.5, 40))}
    lengths = entropy.code_lengths(freq)
    codes = entropy.canonical(lengths)
    words = [format(c, f"0{n}b") for c, n in codes.values()]
    assert len(set(words)) == len(words)
    assert not any(a != b and b.startswith(a) for a in words for b in words)
    assert abs(sum(2.0 ** -n for n in lengths.values()) - 1) < 1e-12   # Kraft: the code is complete
    total = sum(freq.values())
    avg = sum(freq[s] * lengths[s] for s in freq) / total
    h = -sum(n / total * np.log2(n / total) for n in freq.values())
    assert h <= avg < h + 1
    assert entropy.code_lengths({7: 5}) == {7: 1}


def test_symbol_stream_round_trip_including_long_zero_runs():
    rng = np.random.default_rng(3)
    levels = np.zeros((50, 8, 8), np.int32)
    mask = rng.random((50, 8, 8)) < 0.08
    levels[mask] = rng.integers(-300, 300, mask.sum())
    levels[0] = 0                      # an empty block
    levels[1] = 0
    levels[1, 7, 7] = 5                # 62 zeros then a value: needs ZRL symbols
    levels[2] = rng.integers(-5, 6, (8, 8))   # a dense block that ends without EOB
    levels[2, 7, 7] = 1
    for order in (entropy.ZIGZAG, entropy.ROW_ORDER):
        for predict in (True, False):
            dc, ac = entropy.symbols(levels, order, predict)
            lengths = [entropy.code_lengths({s: sum(1 for x in st if x[0] == s) for s in {x[0] for x in st}}) for st in (dc, ac)]
            codes = [entropy.canonical(l) for l in lengths]
            w = entropy.BitWriter()
            entropy.write_stream(w, dc, ac, *codes)
            tables = [{(n, c): s for s, (c, n) in cs.items()} for cs in codes]
            back = entropy.read_blocks(entropy.BitReader(w.to_bytes()), 50, *tables, order, predict)
            assert np.array_equal(back, levels)
    assert any(s == entropy.ZRL for s, _, _ in entropy.symbols(levels)[1])


@pytest.mark.parametrize("opt", [codec.Options(), codec.Options(quality=20), codec.Options(quality=95, subsample=False),
                                 codec.Options(flat_table=True), codec.Options(zigzag=False, predict_dc=False)])
@pytest.mark.parametrize("img", [IMG, ODD], ids=["96x96", "61x83"])
def test_decode_reproduces_exactly_what_the_encoder_quantized(opt, img):
    """Everything after quantization is lossless, so decoding the file must
    give bit for bit the image rebuilt directly from the quantized data."""
    data = codec.encode(img, opt)
    out = codec.decode(data)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out, codec.reconstruct(codec.quantized(img, opt), img.shape[:2], opt))
    assert metrics.psnr(img, out) > (20 if opt.quality <= 20 or opt.flat_table else 24)


def test_quality_trades_size_for_fidelity():
    sizes, quality = [], []
    for q in (10, 30, 60, 90):
        data = codec.encode(IMG, codec.Options(quality=q))
        sizes.append(len(data))
        quality.append(metrics.psnr(IMG, codec.decode(data)))
    assert sizes == sorted(sizes) and quality == sorted(quality)


def test_info_accounts_for_every_byte_and_respects_the_entropy_bound():
    info = {}
    data = codec.encode(IMG, codec.Options(), info)
    assert info["header_bytes"] + sum(info["plane_bytes"]) == len(data)
    assert -8 * 3 < sum(info["bits"].values()) - 8 * sum(info["plane_bytes"]) <= 0   # only padding to whole bytes
    for k in info["bits"]:
        assert info["entropy_bits"][k] <= info["bits"][k] <= info["entropy_bits"][k] + info["symbols"][k]


def test_metrics():
    assert metrics.psnr(IMG, IMG) == float("inf") and metrics.ssim(IMG, IMG) == pytest.approx(1.0)
    noisy = np.clip(IMG.astype(int) + np.random.default_rng(0).integers(-20, 21, IMG.shape), 0, 255).astype(np.uint8)
    assert 20 < metrics.psnr(IMG, noisy) < 30 and metrics.ssim(IMG, noisy) < 0.95


def test_bad_file_is_rejected():
    with pytest.raises(ValueError):
        codec.decode(b"JPEG" + bytes(20))


def test_agrees_with_a_real_jpeg_encoder():
    """Same tables and quality as libjpeg, so size and error should be close."""
    buf = io.BytesIO()
    Image.fromarray(IMG).save(buf, "JPEG", quality=75, optimize=True, subsampling=2)
    theirs = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    data = codec.encode(IMG, codec.Options(quality=75))
    ours = codec.decode(data)
    assert abs(metrics.psnr(IMG, ours) - metrics.psnr(IMG, theirs)) < 1.0
    assert 0.75 < len(data) / len(buf.getvalue()) < 1.25
