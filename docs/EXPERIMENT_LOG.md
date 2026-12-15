# Experiment log

## 1. Stages and tests

Colour, DCT, quantization and entropy coding were written with tests for each, then the container. All 23 tests passed at the first run, including two that compare against outside implementations: the DCT against SciPy, and tables, size and PSNR against Pillow's JPEG encoder.

## 2. First experiment run

Five images, twelve qualities.

- Size relative to libjpeg: mean 0.970, range 0.866 to 0.991. Smallest ratios at the lowest qualities.
- PSNR minus libjpeg's: mean −0.22 dB, range −0.79 to −0.06. Largest deficits at the highest qualities.
- Decoded file equals direct reconstruction on all five images.
- Ablations at quality 75: no DC prediction 1.053×, row order 1.077×, full-resolution colour 1.290×.
- Flat table at the same quality number: 0.50× to 0.77× the size with 0.1 to 3.1 dB lower PSNR.
