"""The manifest must not reveal how many volumes a carrier set holds."""

from __future__ import annotations

import numpy as np
from PIL import Image

from vault import container
from vault.container import KDFParams, Settings


def _carriers(tmp_path, count: int = 2, size: int = 256) -> list:
    rng = np.random.default_rng(11)
    paths = []
    for index in range(count):
        array = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
        path = tmp_path / f"carrier{index}.png"
        Image.fromarray(array).save(path)
        paths.append(path)
    return paths


def _settings(**overrides) -> Settings:
    base = {
        "block_size": 256,
        "overhead": 1.45,
        "kdf": KDFParams(time_cost=1, memory_cost=8, parallelism=1),
    }
    base.update(overrides)
    return Settings(**base)


def test_single_and_dual_volumes_record_the_same_droplet_count(tmp_path) -> None:
    carriers = _carriers(tmp_path)
    payload = bytes(range(256)) * 32
    decoy = bytes(reversed(range(256))) * 32
    settings = _settings()

    single = container.encode(payload, "primary secret", carriers, tmp_path / "single", settings=settings)
    dual = container.encode(
        payload,
        "primary secret",
        carriers,
        tmp_path / "dual",
        decoy=decoy,
        decoy_passphrase="decoy secret",
        settings=settings,
    )

    single_droplets = [record.droplets_embedded for record in single.manifest.carriers]
    dual_droplets = [record.droplets_embedded for record in dual.manifest.carriers]
    assert single_droplets == dual_droplets
    assert [record.bits_used for record in single.manifest.carriers] == [
        record.bits_used for record in dual.manifest.carriers
    ]


def test_droplet_count_follows_the_effective_block_and_overhead(tmp_path) -> None:
    carriers = _carriers(tmp_path)
    payload = bytes(range(256)) * 24
    decoy = bytes(range(255, -1, -1)) * 24

    for block_size, overhead in ((512, 2.0), (64, 1.05)):
        settings = _settings(block_size=block_size, overhead=overhead)
        single = container.encode(
            payload, "primary secret", carriers, tmp_path / f"s{block_size}", settings=settings
        )
        dual = container.encode(
            payload,
            "primary secret",
            carriers,
            tmp_path / f"d{block_size}",
            decoy=decoy,
            decoy_passphrase="decoy secret",
            settings=settings,
        )
        assert [r.droplets_embedded for r in single.manifest.carriers] == [
            r.droplets_embedded for r in dual.manifest.carriers
        ], f"block={block_size} overhead={overhead}"
