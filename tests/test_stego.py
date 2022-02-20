"""Adaptive LSB tests: quality, flat avoidance, capacity, carrier policy."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vault.crypto.kdf import AuthenticationError
from vault.metrics import psnr, ssim
from vault.stego.adaptive_lsb import (
    CapacityError,
    CarrierFormatError,
    capacity_map,
    embed_bits,
    extract_bits,
    image_from_bytes,
    read_carrier,
    slots_for_image,
)
from vault.stego.plausible_deniability import open_any, pack

SALT = b"\x11" * 16


def test_psnr_and_ssim_meet_thresholds(noise_image) -> None:
    carrier = noise_image(256, seed=7)
    volume = b"A"
    slots = slots_for_image(carrier, SALT, volume)
    bit_count = int(0.4 * 256 * 256)
    bits = np.random.default_rng(11).integers(0, 2, bit_count, dtype=np.uint8)
    stego = carrier.copy()
    embed_bits(stego, slots, bits, SALT, volume)
    assert psnr(carrier, stego) >= 42.0
    assert ssim(carrier, stego) >= 0.985
    recovered = extract_bits(stego, slots, bit_count, SALT, volume)
    assert np.array_equal(recovered, bits)


def test_capacity_map_skips_flat_blocks(noise_image) -> None:
    image = noise_image(128, seed=2)
    image[:64] = 96
    report = capacity_map(image, flat_threshold=20.0)
    half = report.mask.shape[0] // 2
    assert report.mask[: half - 1].sum() == 0
    assert report.mask[half + 1 :].mean() > 0.8
    assert report.capacity_bits == int(report.mask.sum()) * 64 * 3
    assert report.eligible_ratio < 0.7


def test_embedding_stays_out_of_flat_blocks(noise_image) -> None:
    image = noise_image(128, seed=4)
    image[:64] = 120
    report = capacity_map(image, flat_threshold=20.0)
    slots = slots_for_image(image, SALT, b"A")
    bits = np.random.default_rng(1).integers(0, 2, 8000, dtype=np.uint8)
    stego = image.copy()
    written = embed_bits(stego, slots, bits, SALT, b"A")
    assert written == bits.size
    changed = np.any(stego != image, axis=2)
    assert changed.sum() > 0
    rows = np.nonzero(changed)[0]
    assert np.all(rows // 8 >= report.mask.shape[0] // 2 - 1)


def test_jpeg_carriers_are_rejected(tmp_path) -> None:
    image = np.full((64, 64, 3), 127, dtype=np.uint8)
    jpeg = tmp_path / "carrier.jpg"
    Image.fromarray(image).save(jpeg, format="JPEG")
    with pytest.raises(CarrierFormatError):
        read_carrier(jpeg)
    with pytest.raises(CarrierFormatError):
        image_from_bytes(jpeg.read_bytes())
    with pytest.raises(CarrierFormatError):
        read_carrier(tmp_path / "missing.png")


def test_wrong_passphrase_is_rejected(fast_kdf, noise_image) -> None:
    images = [noise_image(96, seed=1), noise_image(96, seed=2)]
    packed = pack(
        images,
        b"alpha volume payload",
        b"beta volume payload",
        "alpha secret phrase",
        "beta secret phrase",
        set_salt=b"\x21" * 16,
        kdf_params=fast_kdf,
    )
    payload, volume = open_any(
        list(packed.images), packed.set_salt, "alpha secret phrase", kdf_params=fast_kdf
    )
    assert payload == b"alpha volume payload"
    assert volume == "A"
    with pytest.raises(AuthenticationError):
        open_any(list(packed.images), packed.set_salt, "not the passphrase", kdf_params=fast_kdf)


def test_capacity_is_enforced(noise_image) -> None:
    image = noise_image(64, seed=3)
    slots = slots_for_image(image, SALT, b"A")
    too_many = np.zeros(len(slots) + 1, dtype=np.uint8)
    with pytest.raises(CapacityError):
        embed_bits(image.copy(), slots, too_many, SALT, b"A")
