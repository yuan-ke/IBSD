# Benchmark data

The Section 6 workflows download the four official Fashion-MNIST gzip archives
into `data/fashion-mnist/` on first use. Each archive is verified against the
fixed SHA-256 digest encoded in `src/ibsdcode/benchmark_search.py`. Downloaded
data are ignored by Git and are not included in the release archive.

Dataset rights remain with the Fashion-MNIST publishers. Please cite the
dataset using the reference in the manuscript.
