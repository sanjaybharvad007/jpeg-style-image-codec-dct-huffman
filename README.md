# JPEG-Style Image Codec: DCT, Quantization and Huffman Coding from Scratch

**An image compressor and decompressor written from scratch: colour transform, chroma subsampling, the 8×8 discrete cosine transform, perceptual quantization, zigzag run-length coding and Huffman codes. It is the baseline JPEG pipeline, checked stage by stage and then measured against libjpeg at the same quality settings.**

![Crops at increasing quality](results/figures/crops.png)

*A crop enlarged 2×: the original, then this codec at 0.13, 0.34 and 0.86 bits per pixel (the original is 24). The first shows the 8×8 blocks the method works in.*

| Question | Measured answer |
|---|---|
| How much does it compress? | 23× on average at quality 75 across five photographs. |
| Does it match a real JPEG encoder? | Files are 3% smaller than libjpeg's at the same quality setting, with PSNR 0.2 dB lower, over 60 comparisons. |
| Is the decoder exact? | Decoding a file gives bit for bit the image the encoder's quantized data implies, on every test image. |
| How good is Huffman coding here? | Within 0.7% of the entropy bound for the symbols it codes. |
| Which technique saves the most? | Halving colour resolution: files are 29% larger without it. Zigzag ordering saves 8%, DC prediction 5%. |
| Is the standard quantization table better? | Not by any number I could compute: a flat table gives 0.6 to 2.0 dB higher PSNR at the same file size. |

The output is this project's own file format, not a `.jpg`: the compression is JPEG's, the container is not. Pure Python and NumPy.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [How it works](#2-how-it-works)
3. [Setup](#3-setup)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **The pipeline reproduces libjpeg closely.** With the same tables and quality scaling, size is 87% to 99% of libjpeg's (mean 97%) and PSNR is 0.06 to 0.79 dB lower (mean 0.22). | §4.1 |
| 2 | **Its small advantage in size is the container, not the compression.** The gap is largest at the lowest qualities, where a JPEG file's fixed headers are a large part of a tiny file. | §4.1 |
| 3 | **Its small deficit in quality is the colour upsampling.** This decoder doubles colour samples by repetition; libjpeg interpolates. The deficit grows with quality, as other errors shrink. | §4.1 |
| 4 | **86% of quantized coefficients are zero** at quality 75. Everything after quantization is about coding zeros cheaply. | §4.2 |
| 5 | **Brightness detail is 79% of the file.** Colour, at a quarter of the samples and with coarser steps, is 12%. | §4.2 |
| 6 | **Huffman coding is within 0.7% of the best any symbol-by-symbol code could do**, with tables built per image. libjpeg's default fixed tables cost 3% more at quality 70 and up to 54% more at quality 10. | §4.2 |
| 7 | **The perceptual quantization table lowers PSNR.** At equal file size a single step size for all frequencies scores 0.6 to 2.0 dB higher on all five images, and higher SSIM on four. The standard table rests on human viewing experiments that these metrics do not capture and that I did not repeat. | §4.3 |
| 8 | **It is 30 to 60 times slower than libjpeg**, being Python. | §4.4 |

---

## 2. How it works

```
RGB -> luma + 2 colour planes -> colour at half resolution -> 8x8 blocks -> DCT
    -> divide by step sizes and round -> zigzag order -> runs of zeros -> Huffman codes -> file
```

1. **Colour transform** (`codec/color.py`). RGB becomes one brightness plane (luma) and two colour-difference planes. Detail is mostly in the first.
2. **Chroma subsampling.** The two colour planes are averaged down to half resolution in each direction. Vision is much less sharp for colour than for brightness.
3. **DCT** (`codec/dct.py`). Each 8×8 block is rewritten as a weighted sum of 64 cosine patterns, from flat to finely checkered. For photographs nearly all the weight lands on the first few.
4. **Quantization** (`codec/quant.py`). Each weight is divided by a step size and rounded. This is the only step that loses information. The standard table uses small steps for coarse patterns and large ones for fine patterns; a quality setting from 1 to 100 scales it.
5. **Zigzag and run-length** (`codec/entropy.py`). The 64 numbers are read from coarse to fine, which gathers the zeros at the end. The block average (DC) is stored as a difference from the previous block's. The rest (AC) become events of the form "n zeros, then this value", with a single symbol for "the rest is zero".
6. **Huffman coding.** Events that occur often get short codes. The code is built from each image's own statistics and stored in the file as a list of code lengths.

Decoding runs the same steps backwards. Steps 5 and 6 are exactly reversible.

---

## 3. Setup

- **Images**: five photographs bundled with scikit-learn and scikit-image, loaded from those installed packages (not stored here):

| Image | Size |
|---|---|
| china | 640×427 |
| flower | 640×427 |
| coffee | 600×400 |
| chelsea | 451×300 |
| rocket | 640×427 |

- **Reference**: libjpeg-turbo 3 through Pillow 13, with 4:2:0 subsampling and optimized Huffman tables, at the same quality numbers. This codec uses the same quantization tables and the same quality-to-table formula; a test confirms the tables are identical to the ones Pillow writes.
- **Metrics**: bits per pixel; PSNR over RGB; SSIM on luma.
- **Qualities**: 5 to 95 in twelve steps.

Two of the images were distributed as JPEG files, so they have been through this kind of compression once already. That may flatter any JPEG-like codec on them.

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md).

### 4.1 Against libjpeg

![Rate-distortion](results/figures/fig1_rate_distortion.png)

At the same quality setting (three of the five images shown; the others are in the tables file):

| Image | Quality | This codec: bits/pixel, PSNR | Size relative to libjpeg | PSNR difference |
|---|---:|---|---:|---:|
| china | 10 | 0.33, 22.6 dB | 0.97 | −0.07 dB |
| china | 50 | 1.15, 27.0 dB | 0.98 | −0.09 dB |
| china | 90 | 2.84, 33.5 dB | 0.99 | −0.46 dB |
| flower | 10 | 0.16, 28.2 dB | 0.95 | −0.21 dB |
| flower | 50 | 0.50, 32.9 dB | 0.98 | −0.31 dB |
| flower | 90 | 1.36, 36.3 dB | 0.98 | −0.76 dB |
| chelsea | 10 | 0.21, 28.4 dB | 0.93 | −0.09 dB |
| chelsea | 50 | 0.75, 33.8 dB | 0.97 | −0.10 dB |
| chelsea | 90 | 2.00, 38.9 dB | 0.99 | −0.16 dB |

The two curves lie on top of each other, which is the point: same transform, same tables, same kind of entropy code. The two differences that remain have ordinary explanations.

- **Size.** A JPEG file carries several hundred bytes of markers and tables regardless of content; this format's header is smaller. On the smallest image this codec's file is 13% smaller than libjpeg's at quality 5 and 1% smaller at quality 90.
- **Quality.** After decoding, colour planes must be brought back to full resolution. libjpeg interpolates between samples; this decoder repeats each one. The resulting error is small and constant, so it matters more as everything else gets more accurate.

Neither explanation was isolated experimentally (for example by adding interpolation and re-measuring).

### 4.2 Where the bits go, and what each technique saves

![Ablation](results/figures/fig2_ablation.png)

At quality 75, averaged over the five images:

| | |
|---|---:|
| Compression against raw RGB | 22.9× |
| Quantized coefficients equal to zero | 86% |
| Bits spent on luma AC / luma DC / chroma AC / chroma DC | 79% / 8% / 9% / 3% |
| Huffman bits relative to the entropy bound | 1.007 |

Removing one technique at a time:

| Removed | File size | PSNR |
|---|---:|---:|
| DC prediction | +5% | unchanged |
| Zigzag (rows instead) | +8% | unchanged |
| Chroma subsampling | +29% | +0.8 to +2.4 dB |

DC prediction and zigzag are free: they change only how the same numbers are written down. Subsampling is the one real trade, a quarter of the file for a decibel or two.

Building Huffman tables per image is also nearly free and worth having: libjpeg with its fixed default tables writes files 3% larger at quality 70, and up to 54% larger at quality 10, where the default tables fit the statistics worst.

### 4.3 The quantization table

![Quantization tables](results/figures/fig3_quantization_tables.png)

The standard table is the heart of JPEG's claim to be perceptual, so I compared it with the simplest alternative: one step size for every frequency. At the file size the standard table produces at quality 70:

| Image | Bits/pixel | PSNR, standard | PSNR, flat | SSIM, standard | SSIM, flat |
|---|---:|---:|---:|---:|---:|
| china | 1.62 | 29.13 | 31.14 | 0.9489 | 0.9636 |
| flower | 0.68 | 34.01 | 34.80 | 0.9767 | 0.9717 |
| coffee | 1.21 | 31.66 | 32.80 | 0.9380 | 0.9402 |
| chelsea | 1.05 | 35.36 | 35.98 | 0.9527 | 0.9559 |
| rocket | 0.71 | 31.43 | 32.36 | 0.9638 | 0.9697 |

The flat table wins on PSNR everywhere and on SSIM on four of five. That is expected for PSNR: it counts every error equally, and equal step sizes minimise exactly that. The standard table deliberately puts more error into fine detail, where the people in the original experiments did not notice it. Neither metric here knows what people notice, and I did not run a viewing test, so this project cannot say which table looks better; only that the standard one is not better by these numbers.

### 4.4 Correctness and speed

For all five images, decoding the compressed file gives exactly the image computed directly from the encoder's quantized coefficients: the entropy coding loses nothing.

Encoding takes 0.03 to 0.15 seconds and decoding 0.03 to 0.08; libjpeg takes about 2 milliseconds for either.

---

## 5. What did not work

- **Comparing quantization tables at the same quality number.** My first ablation reported the flat table as "40% smaller with 1.3 dB lower PSNR", which says nothing: both size and error changed. The comparison only means something at equal file size, so the flat table now has its own curve and is read off at the standard table's bit rate (§4.3).
- **I expected the perceptual table to win on SSIM even if it lost on PSNR.** It does on one image of five.
- **I expected to be several percent worse than libjpeg, not smaller.** The size advantage is headers, not skill (§4.1).
- **Decoding in the experiment loop was too slow** to run for every quality, table and image, so the sweeps compute the decoded image directly from the quantized data. That shortcut is only legitimate because a test and a per-image check confirm the real decoder returns the identical image.

---

## 6. Limitations

- **Not a JPEG file.** No JFIF markers, so no other program can open the output. The pipeline is baseline JPEG's; interoperability was not the goal.
- **Baseline only.** No progressive mode, no arithmetic coding, no restart markers, no 4:2:2, no greyscale mode, no trellis quantization or any encoder-side optimization.
- **Colour upsampling by repetition**, which costs up to 0.8 dB against libjpeg (§4.1).
- **Slow.** Python loops over symbols; 30 to 60 times libjpeg's time.
- **Huffman codes are not length-limited.** Real JPEG caps codes at 16 bits; the longest here was 16, by luck of the data.
- **Five smallish photographs**, two of them previously JPEG-compressed. No large or synthetic test set, no text or line art.
- **PSNR and SSIM only.** No perceptual study, which is the only thing that could settle §4.3.
- **Floating-point DCT.** Results could differ in the last bit between machines; the exactness checks compare encoder and decoder on the same machine.

---

## 7. Reproducing

Requirements: Python 3.10+, `pip install -r requirements.txt`.

```bash
make test                                            # 23 tests, under a second
python3 scripts/compress.py photo.png photo.jsc --quality 60
python3 scripts/compress.py photo.jsc back.png
python3 scripts/run_experiments.py                   # about 30 seconds
python3 scripts/report.py
```

The comparison numbers depend on the installed libjpeg and on which sample images your scikit-learn and scikit-image versions bundle.

---

## 8. Repository layout

```
codec/
  color.py     RGB <-> YCbCr, padding, chroma down- and upsampling
  dct.py       8x8 DCT as a matrix; cutting planes into blocks
  quant.py     standard tables, quality scaling, quantize and dequantize
  entropy.py   zigzag, run-length symbols, Huffman codes, bit reader and writer
  codec.py     encode, decode and the file format
  metrics.py   PSNR and SSIM
  images.py    test photographs and a synthetic image
scripts/
  compress.py          compress or decompress a file
  run_experiments.py   rate-distortion sweep, ablations, decode checks
  report.py            figures and tables
tests/         23 tests
results/       measurements, tables, figures
docs/
  DESIGN.md          format and decisions
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **DCT** equals SciPy's orthonormal DCT, inverts exactly and preserves energy.
- **Colour**: round trip within one level; grey has zero colour difference; padding and resampling shapes.
- **Quantization tables** equal the ones Pillow writes into a JPEG at the same quality.
- **Zigzag** is a permutation in order of increasing frequency.
- **Value coding** round-trips every integer from −2047 to 2047.
- **Huffman codes** are prefix-free, complete (Kraft sum of 1) and within one bit per symbol of entropy.
- **Symbol streams** round-trip, including empty blocks, runs of more than 15 zeros and blocks with no end marker, in both scan orders with and without DC prediction.
- **End to end**: decoding equals direct reconstruction exactly for five option sets on two image sizes, one of them not a multiple of 8 or 2.
- **Accounting**: header plus planes equals the file size; every stream is at or above its entropy bound.
- **Against libjpeg**: PSNR within 1 dB and size within 25% at quality 75.

---

## 10. References

- Wallace. *The JPEG Still Picture Compression Standard.* Communications of the ACM, 1991.
- ITU-T Recommendation T.81 (ISO/IEC 10918-1). *Digital Compression and Coding of Continuous-Tone Still Images*, 1992. (Annex K: the quantization and Huffman tables.)
- Ahmed, Natarajan, Rao. *Discrete Cosine Transform.* IEEE Transactions on Computers, 1974.
- Huffman. *A Method for the Construction of Minimum-Redundancy Codes.* Proceedings of the IRE, 1952.
- Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing, 2004.
- Independent JPEG Group. *libjpeg* (quality scaling of the tables).

## Licence

MIT. See [LICENSE](LICENSE).
