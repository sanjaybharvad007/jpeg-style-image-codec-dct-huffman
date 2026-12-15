# Experiment log

## 1. Stages and tests

Colour, DCT, quantization and entropy coding were written with tests for each, then the container. All 23 tests passed at the first run, including two that compare against outside implementations: the DCT against SciPy, and tables, size and PSNR against Pillow's JPEG encoder.
