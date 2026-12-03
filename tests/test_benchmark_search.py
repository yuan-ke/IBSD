from __future__ import annotations

import gzip
import hashlib
import struct

import numpy as np

import ibsdcode.benchmark_search as benchmark
from ibsdcode.benchmark_search import BenchmarkSearchConfig, load_fashion_benchmark
from ibsdcode.realdata import balanced_subsample


def _write_idx(path, array: np.ndarray) -> None:
    array = np.asarray(array, dtype=np.uint8)
    header = struct.pack(">BBBB", 0, 0, 8, array.ndim)
    shape = b"".join(struct.pack(">I", size) for size in array.shape)
    with gzip.open(path, "wb") as handle:
        handle.write(header + shape + array.tobytes())


def test_fashion_loader_checks_archives_and_recreates_fixed_split(tmp_path, monkeypatch):
    train_labels = np.repeat(np.arange(10, dtype=np.uint8), 2)
    train_images = np.arange(20 * 4, dtype=np.uint8).reshape(20, 2, 2)
    test_labels = np.arange(10, dtype=np.uint8)
    test_images = np.arange(10 * 4, dtype=np.uint8).reshape(10, 2, 2)
    payloads = {
        "train-labels-idx1-ubyte.gz": train_labels,
        "train-images-idx3-ubyte.gz": train_images,
        "t10k-labels-idx1-ubyte.gz": test_labels,
        "t10k-images-idx3-ubyte.gz": test_images,
    }
    for name, array in payloads.items():
        _write_idx(tmp_path / name, array)
    monkeypatch.setattr(
        benchmark,
        "FASHION_SHA256",
        {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in payloads},
    )

    splits, tasks = load_fashion_benchmark(
        BenchmarkSearchConfig(fashion_validation_per_class=1),
        tmp_path,
        download=False,
    )
    assert len(tasks) == 45
    assert tasks[0] == (0, 1) and tasks[-1] == (8, 9)
    assert splits["train"][0].shape == (10, 2, 2)
    assert splits["validation"][0].shape == (10, 2, 2)
    assert splits["test"][0].shape == (10, 2, 2)


def test_balanced_subsample_is_reproducible_and_balanced():
    X = np.arange(24 * 4, dtype=float).reshape(24, 2, 2)
    y = np.repeat([0, 1], 12)
    first = balanced_subsample(X, y, n_per_class=5, seed=2026)
    second = balanced_subsample(X, y, n_per_class=5, seed=2026)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert np.bincount(first[1]).tolist() == [5, 5]
