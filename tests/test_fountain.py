"""Fountain code unit tests: distribution, round-trip, loss, integrity."""

from __future__ import annotations

import math
import random

import pytest

from vault.fountain.lt_codes import (
    Droplet,
    FountainError,
    IntegrityError,
    LTDecoder,
    LTEncoder,
    droplet_indices,
    robust_soliton,
)

BLOCK_SIZE = 64


def make_blocks(k: int, block_size: int = BLOCK_SIZE, seed: int = 0) -> list[bytes]:
    rng = random.Random(seed)
    return [rng.randbytes(block_size) for _ in range(k)]


def feed(droplets, k: int, block_size: int = BLOCK_SIZE) -> LTDecoder:
    decoder = LTDecoder(k, block_size)
    for droplet in droplets:
        decoder.add_droplet(droplet)
    decoder.finish()
    return decoder


def test_robust_soliton_is_a_cumulative_distribution() -> None:
    table = robust_soliton(64)
    assert len(table) == 64
    assert table == sorted(table)
    assert table[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in table)
    with pytest.raises(ValueError):
        robust_soliton(0)
    with pytest.raises(ValueError):
        robust_soliton(32, c=0.0)
    with pytest.raises(ValueError):
        robust_soliton(32, delta=1.5)


def test_roundtrip_for_small_block_counts() -> None:
    for k in (8, 32, 128):
        blocks = make_blocks(k, seed=k)
        droplets = LTEncoder(BLOCK_SIZE, seed=k).encode(blocks, max(math.ceil(k * 2.0), k + 16))
        decoder = feed(droplets, k)
        assert decoder.complete
        assert decoder.blocks == blocks
        assert decoder.received == len(droplets)


def test_forty_percent_loss_recovers_across_ten_seeds() -> None:
    k = 64
    for seed in range(10):
        blocks = make_blocks(k, block_size=32, seed=seed)
        droplets = LTEncoder(32, seed=seed).encode(blocks, math.ceil(k * 2.6))
        rng = random.Random(seed ^ 0xD0D0)
        kept = [droplet for droplet in droplets if rng.random() >= 0.40]
        assert len(kept) >= k
        decoder = feed(kept, k, block_size=32)
        assert decoder.complete, f"seed {seed} recovered {decoder.decoded}/{k}"
        assert decoder.blocks == blocks


def test_duplicate_droplets_are_ignored() -> None:
    k = 16
    blocks = make_blocks(k, block_size=48, seed=1)
    droplets = LTEncoder(48, seed=2).encode(blocks, k + 16)
    decoder = LTDecoder(k, 48)
    decoder.add_droplet(droplets[0])
    received = decoder.received
    decoder.add_droplet(droplets[0])
    assert decoder.received == received
    assert decoder.dud >= 1
    for droplet in droplets:
        decoder.add_droplet(droplet)
    assert decoder.finish()
    assert decoder.blocks == blocks


def test_corrupt_droplet_fails_integrity_check() -> None:
    k = 16
    blocks = make_blocks(k, seed=3)
    droplet = LTEncoder(64, seed=4).droplet(blocks)
    decoder = LTDecoder(k, 64)
    with pytest.raises(IntegrityError):
        decoder.add_droplet(droplet, expected_id=b"\x00" * 8)
    corrupted = Droplet(droplet.seed, bytes([droplet.data[0] ^ 0xFF]) + droplet.data[1:])
    assert corrupted.droplet_id != droplet.droplet_id
    with pytest.raises(IntegrityError):
        LTDecoder(k, 64).add_droplet(corrupted, expected_id=droplet.droplet_id)


def test_incomplete_decoder_reports_progress() -> None:
    k = 128
    blocks = make_blocks(k, block_size=32, seed=5)
    droplets = LTEncoder(32, seed=6).encode(blocks, 4)
    decoder = LTDecoder(k, 32)
    for droplet in droplets:
        decoder.add_droplet(droplet)
    assert not decoder.complete
    assert 0.0 <= decoder.progress() < 1.0
    assert decoder.decoded <= 4
    assert not decoder.finish()


@pytest.mark.parametrize("k", [8, 32, 128, 512])
def test_one_point_four_five_overhead_recovers_twenty_seeds(k: int) -> None:
    """The spec's guarantee: ceil(1.45 k) droplets reconstruct the file, twenty seeds over."""
    blocks = make_blocks(k, block_size=16, seed=k)
    for seed in range(20):
        encoder = LTEncoder(16, seed)
        droplets = encoder.encode(blocks, int(round(k * 1.45)))
        decoder = LTDecoder(k, 16)
        for droplet in droplets:
            decoder.add_droplet(droplet)
        assert decoder.finish() is True, f"k={k} seed={seed} did not finish"
        assert decoder.blocks == blocks, f"k={k} seed={seed} produced wrong blocks"


def test_encoder_stream_is_deterministic() -> None:
    blocks = make_blocks(32, seed=7)
    # Enough droplets to get past the systematic prefix, which is seed independent by design.
    first = LTEncoder(64, seed=9).encode(blocks, 40)
    second = LTEncoder(64, seed=9).encode(blocks, 40)
    third = LTEncoder(64, seed=10).encode(blocks, 40)
    assert [item.to_bytes() for item in first] == [item.to_bytes() for item in second]
    assert [item.to_bytes() for item in first] != [item.to_bytes() for item in third]


def test_droplet_frame_and_index_set_roundtrip() -> None:
    k = 24
    blocks = make_blocks(k, block_size=32, seed=8)
    droplet = LTEncoder(32, seed=9).droplet(blocks)
    parsed = Droplet.from_bytes(droplet.to_bytes())
    assert parsed == droplet
    indices = droplet_indices(droplet.seed, k)
    assert len(set(indices)) == len(indices)
    assert all(0 <= index < k for index in indices)
    payload = bytearray(32)
    for index in indices:
        for offset, value in enumerate(blocks[index]):
            payload[offset] ^= value
    assert bytes(payload) == droplet.data
    with pytest.raises(FountainError):
        Droplet.from_bytes(b"\x00\x00")
