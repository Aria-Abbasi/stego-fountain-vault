"""Shared fixtures: deterministic carriers and fast (still real) Argon2id."""

from __future__ import annotations

import numpy as np
import pytest

from vault.crypto.kdf import KDFParams
from vault.stego.adaptive_lsb import write_carrier


@pytest.fixture(autouse=True)
def reduced_kdf_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAULT_KDF_TIME_COST", "1")
    monkeypatch.setenv("VAULT_KDF_MEMORY_KIB", "8192")
    monkeypatch.setenv("VAULT_KDF_PARALLELISM", "1")


@pytest.fixture
def fast_kdf() -> KDFParams:
    return KDFParams(time_cost=1, memory_cost=8192, parallelism=1)


@pytest.fixture
def noise_image():
    def make(size: int = 128, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)

    return make


@pytest.fixture
def carrier_set(tmp_path, noise_image):
    paths = []
    images = []
    for index in range(2):
        image = noise_image(256, seed=100 + index)
        path = tmp_path / f"carrier-{index}.png"
        write_carrier(image, path)
        paths.append(path)
        images.append(image)
    return paths, images
