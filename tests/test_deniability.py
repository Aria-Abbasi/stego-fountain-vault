"""Dual-volume separation, tamper handling, and region invariants."""

from __future__ import annotations

import pytest

from vault.crypto.kdf import AuthenticationError
from vault.stego.plausible_deniability import (
    VOLUME_A,
    VOLUME_B,
    build_plan,
    open_any,
    open_volume,
    pack,
)

PAYLOAD_A = b"volume A: quarterly numbers" * 6
PAYLOAD_B = b"volume B: holiday plans" * 4
SET_SALT = b"\x31" * 16


def make_pack(noise_image, fast_kdf):
    images = [noise_image(128, seed=21), noise_image(128, seed=22)]
    return pack(
        images,
        PAYLOAD_A,
        PAYLOAD_B,
        "first secret phrase",
        "second secret phrase",
        set_salt=SET_SALT,
        kdf_params=fast_kdf,
    )


def test_single_volume_fills_the_reserved_region(noise_image, fast_kdf) -> None:
    """One volume must not be distinguishable from two by counting changed pixels."""
    images = [noise_image(128, seed=31), noise_image(128, seed=32)]
    single = pack(
        images,
        PAYLOAD_A,
        None,
        "first secret phrase",
        None,
        set_salt=SET_SALT,
        kdf_params=fast_kdf,
    )
    dual = pack(
        images,
        PAYLOAD_A,
        PAYLOAD_B,
        "first secret phrase",
        "second secret phrase",
        set_salt=SET_SALT,
        kdf_params=fast_kdf,
    )
    single_bits = sum(single.per_image_bits)
    dual_bits = sum(dual.per_image_bits)
    assert single_bits > 0
    # Both packs write the same two regions, so the embedded bit counts are within a few percent.
    assert abs(single_bits - dual_bits) / dual_bits < 0.05
    # And the single-volume pack still opens exactly.
    assert (
        open_volume(list(single.images), single.set_salt, VOLUME_A, "first secret phrase", kdf_params=fast_kdf)
        == PAYLOAD_A
    )


def test_dual_volumes_open_independently(noise_image, fast_kdf) -> None:
    packed = make_pack(noise_image, fast_kdf)
    image_a, id_a = open_any(
        list(packed.images), packed.set_salt, "first secret phrase", kdf_params=fast_kdf
    )
    image_b, id_b = open_any(
        list(packed.images), packed.set_salt, "second secret phrase", kdf_params=fast_kdf
    )
    assert (image_a, id_a) == (PAYLOAD_A, "A")
    assert (image_b, id_b) == (PAYLOAD_B, "B")
    assert image_a != image_b


def test_open_order_does_not_matter(noise_image, fast_kdf) -> None:
    packed = make_pack(noise_image, fast_kdf)
    second = open_volume(
        list(packed.images), packed.set_salt, VOLUME_B, "second secret phrase", kdf_params=fast_kdf
    )
    first = open_volume(
        list(packed.images), packed.set_salt, VOLUME_A, "first secret phrase", kdf_params=fast_kdf
    )
    assert second == PAYLOAD_B
    assert first == PAYLOAD_A
    with pytest.raises(AuthenticationError):
        open_volume(
            list(packed.images), packed.set_salt, VOLUME_A, "second secret phrase", kdf_params=fast_kdf
        )


def test_wrong_passphrase_is_rejected(noise_image, fast_kdf) -> None:
    packed = make_pack(noise_image, fast_kdf)
    with pytest.raises(AuthenticationError):
        open_any(list(packed.images), packed.set_salt, "wrong passphrase here", kdf_params=fast_kdf)
    with pytest.raises(AuthenticationError):
        open_volume(
            list(packed.images), packed.set_salt, VOLUME_B, "wrong passphrase here", kdf_params=fast_kdf
        )


def test_tampering_one_carrier_fails_cleanly(noise_image, fast_kdf) -> None:
    packed = make_pack(noise_image, fast_kdf)
    tampered = [image.copy() for image in packed.images]
    tampered[0][24:88, 24:88, :] ^= 1
    with pytest.raises(AuthenticationError):
        open_any(tampered, packed.set_salt, "first secret phrase", kdf_params=fast_kdf)
    with pytest.raises(AuthenticationError):
        open_any(tampered, packed.set_salt, "second secret phrase", kdf_params=fast_kdf)


def test_volume_regions_are_disjoint(noise_image) -> None:
    images = [noise_image(96, seed=1), noise_image(96, seed=2)]
    plan = build_plan(images, b"\x41" * 16)
    assert len(plan.a_slots) == plan.region_bits
    assert len(plan.b_slots) == plan.region_bits
    assert plan.region_bytes * 8 == plan.region_bits
    assert set(plan.a_slots).isdisjoint(set(plan.b_slots))
    assert all(owner in (0, 1) for owner, _ in plan.a_slots)
