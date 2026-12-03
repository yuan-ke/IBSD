"""Fashion-MNIST loading and integrity-checked download utilities."""

from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.request
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np


FASHION_BASE_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/"
    "fashion-mnist/master/data/fashion"
)
FASHION_SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


@dataclass(frozen=True)
class BenchmarkSearchConfig:
    """Fixed Fashion-MNIST split used by the manuscript workflows."""

    fashion_validation_per_class: int = 1000
    fashion_split_seed: int = 3141


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_fashion_mnist(data_directory: str | Path) -> Path:
    """Download missing Fashion-MNIST archives and verify every checksum."""

    directory = Path(data_directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in FASHION_SHA256.items():
        destination = directory / name
        if destination.is_file() and _file_sha256(destination) == expected:
            continue
        temporary = destination.with_suffix(destination.suffix + ".download")
        temporary.unlink(missing_ok=True)
        request = urllib.request.Request(
            f"{FASHION_BASE_URL}/{name}",
            headers={"User-Agent": "IBSD-reproducibility/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                temporary.write_bytes(response.read())
            actual = _file_sha256(temporary)
            if actual != expected:
                raise ValueError(
                    f"Fashion-MNIST SHA-256 mismatch for {name}: "
                    f"expected {expected}, found {actual}"
                )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return directory


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count = struct.unpack(">II", stream.read(8))
        values = np.frombuffer(stream.read(), dtype=np.uint8)
    if magic != 2049 or values.size != count:
        raise ValueError(f"invalid IDX label file: {path}")
    return values.astype(np.int64)


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
        values = np.frombuffer(stream.read(), dtype=np.uint8)
    if magic != 2051 or values.size != count * rows * columns:
        raise ValueError(f"invalid IDX image file: {path}")
    return values.reshape(count, rows, columns).astype(np.float64) / 255.0


def load_fashion_benchmark(
    config: BenchmarkSearchConfig,
    data_directory: str | Path,
    *,
    download: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], tuple[tuple[int, int], ...]]:
    """Load the official Fashion-MNIST splits used in Section 6."""

    directory = Path(data_directory)
    if download:
        ensure_fashion_mnist(directory)
    for name, expected in FASHION_SHA256.items():
        path = directory / name
        if not path.is_file() or _file_sha256(path) != expected:
            raise ValueError(f"Fashion-MNIST integrity check failed: {path}")

    train_images = _read_idx_images(directory / "train-images-idx3-ubyte.gz")
    train_target = _read_idx_labels(directory / "train-labels-idx1-ubyte.gz")
    test_images = _read_idx_images(directory / "t10k-images-idx3-ubyte.gz")
    test_target = _read_idx_labels(directory / "t10k-labels-idx1-ubyte.gz")

    generator = np.random.default_rng(config.fashion_split_seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in range(10):
        indices = np.flatnonzero(train_target == label)
        indices = indices[generator.permutation(indices.size)]
        validation_indices.extend(indices[: config.fashion_validation_per_class])
        train_indices.extend(indices[config.fashion_validation_per_class :])
    splits = {
        "train": (
            train_images[np.asarray(train_indices)].copy(),
            train_target[np.asarray(train_indices)].copy(),
        ),
        "validation": (
            train_images[np.asarray(validation_indices)].copy(),
            train_target[np.asarray(validation_indices)].copy(),
        ),
        "test": (test_images, test_target),
    }
    return splits, tuple(combinations(range(10), 2))
