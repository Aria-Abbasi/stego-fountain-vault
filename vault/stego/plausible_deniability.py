"""Two independent encrypted volumes hidden in one carrier set.

Each volume owns a pseudorandom subset of the eligible LSB slots. Volume B
claims its slots first; volume A walks its own permutation and skips slots
already claimed by B. Both regions are byte aligned and exactly the same size,
so neither can be told apart from random channel noise, and opening one volume
never exposes the other. Salts are derived from a per-set random salt kept in
the container manifest (documented as transferable out of band).
"""

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vault.crypto.kdf import (
    DEFAULT_KDF,
    NONCE_SIZE,
    TAG_SIZE,
    AuthenticationError,
    KDFParams,
    decrypt,
    derive_key,
    encrypt,
)
from vault.stego.adaptive_lsb import (
    CapacityError,
    StegoError,
    capacity_map,
    embed_bits,
    extract_bits,
    slots_for_image,
)

SET_SALT_SIZE = 16
SHARE = 0.45
LENGTH_PREFIX = struct.Struct(">I")
MIN_REGION_BYTES = NONCE_SIZE + TAG_SIZE + LENGTH_PREFIX.size + 8
VOLUME_A = b"A"
VOLUME_B = b"B"


class DeniabilityError(StegoError):
    """Raised when a dual-volume pack or open cannot be completed."""


@dataclass(frozen=True)
class RegionPlan:
    a_slots: tuple[tuple[int, int], ...]
    b_slots: tuple[tuple[int, int], ...]
    region_bits: int
    per_image_capacity: tuple[int, ...]

    @property
    def region_bytes(self) -> int:
        return self.region_bits // 8

    @property
    def max_payload(self) -> int:
        return self.region_bytes - NONCE_SIZE - TAG_SIZE - LENGTH_PREFIX.size


@dataclass(frozen=True)
class VolumeRecord:
    volume_id: str
    bits_used: int
    payload_len: int
    salt: bytes


@dataclass(frozen=True)
class PackResult:
    images: tuple[np.ndarray, ...]
    set_salt: bytes
    region_bits: int
    per_image_bits: tuple[int, ...]
    volume_a: VolumeRecord
    volume_b: VolumeRecord | None


def derive_volume_salt(set_salt: bytes, volume_id: bytes) -> bytes:
    if len(set_salt) != SET_SALT_SIZE:
        raise DeniabilityError("set salt must be 16 bytes")
    return hashlib.blake2b(set_salt + b"/salt/" + bytes(volume_id), digest_size=16).digest()


def _concatenate(per_image: Sequence[np.ndarray]) -> np.ndarray:
    if not per_image:
        raise DeniabilityError("at least one carrier is required")
    return np.concatenate(per_image)


def _take_slots(
    perms: Sequence[np.ndarray],
    target: int,
    claimed: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Draw target free slots, spread proportionally over the carriers."""

    sizes = [int(perm.size) for perm in perms]
    total = sum(sizes)
    if total == 0:
        raise CapacityError("carriers provide no eligible slots")
    quotas = [target * size // total for size in sizes]
    quotas[-1] += target - sum(quotas)
    taken: list[tuple[int, int]] = []
    for image_index, perm in enumerate(perms):
        wanted = quotas[image_index]
        if wanted <= 0:
            continue
        for slot in perm:
            key = (image_index, int(slot))
            if key in claimed:
                continue
            taken.append(key)
            wanted -= 1
            if wanted == 0 or len(taken) == target:
                break
        if len(taken) == target:
            return taken
    seen = set(taken)
    for image_index, perm in enumerate(perms):
        for slot in perm:
            key = (image_index, int(slot))
            if key in claimed or key in seen:
                continue
            taken.append(key)
            seen.add(key)
            if len(taken) == target:
                return taken
    return taken


def build_plan(
    images: Sequence[np.ndarray],
    set_salt: bytes,
    flat_threshold: float = 20.0,
    share: float = SHARE,
) -> RegionPlan:
    if not 0.05 <= share <= 0.5:
        raise ValueError("share must be between 0.05 and 0.5")
    capacities = tuple(capacity_map(image, flat_threshold).capacity_bits for image in images)
    salt_a = derive_volume_salt(set_salt, VOLUME_A)
    salt_b = derive_volume_salt(set_salt, VOLUME_B)
    perms_a = [slots_for_image(image, salt_a, VOLUME_A, flat_threshold) for image in images]
    perms_b = [slots_for_image(image, salt_b, VOLUME_B, flat_threshold) for image in images]
    total_slots = sum(int(perm.size) for perm in perms_a)
    region_bytes = int(total_slots * share) // 8
    if region_bytes < MIN_REGION_BYTES:
        raise CapacityError("carrier set is too small for an encrypted volume")
    region_bits = region_bytes * 8

    b_slots = _take_slots(perms_b, region_bits, set())
    claimed = set(b_slots)
    a_slots = _take_slots(perms_a, region_bits, claimed)
    if len(a_slots) != region_bits:
        raise CapacityError("volume A region could not be filled without overlap")
    return RegionPlan(
        a_slots=tuple(a_slots),
        b_slots=tuple(b_slots),
        region_bits=region_bits,
        per_image_capacity=capacities,
    )


def _seal_volume(
    payload: bytes,
    passphrase: str,
    salt: bytes,
    volume_id: bytes,
    region_bytes: int,
    params: KDFParams,
) -> bytes:
    plaintext_size = region_bytes - NONCE_SIZE - TAG_SIZE
    body = LENGTH_PREFIX.pack(len(payload)) + payload
    if len(body) > plaintext_size:
        raise CapacityError(
            f"volume {volume_id.decode()} payload does not fit the carrier region"
        )
    plaintext = body + os.urandom(plaintext_size - len(body))
    sealed = encrypt(derive_key(passphrase, salt, params), plaintext, volume_id)
    if len(sealed) != region_bytes:
        raise DeniabilityError("sealed volume length does not match the planned region")
    return sealed


def _open_volume(
    sealed: bytes,
    passphrase: str,
    salt: bytes,
    volume_id: bytes,
    params: KDFParams,
) -> bytes:
    plaintext = decrypt(derive_key(passphrase, salt, params), sealed, volume_id)
    if len(plaintext) < LENGTH_PREFIX.size:
        raise AuthenticationError("volume plaintext is too short")
    (length,) = LENGTH_PREFIX.unpack(plaintext[: LENGTH_PREFIX.size])
    body = plaintext[LENGTH_PREFIX.size :]
    if length > len(body) or length + LENGTH_PREFIX.size > len(plaintext):
        raise AuthenticationError("volume length prefix is invalid")
    return body[:length]


def _embed_region(
    images: Sequence[np.ndarray],
    slots: Sequence[tuple[int, int]],
    sealed: bytes,
    salt: bytes,
    volume_id: bytes,
) -> tuple[int, ...]:
    bit_array = np.unpackbits(np.frombuffer(sealed, dtype=np.uint8))
    if bit_array.size != len(slots):
        raise DeniabilityError("region size mismatch")
    used = [0] * len(images)
    cursor = 0
    for image_index, image in enumerate(images):
        local_slots = [int(slot) for owner, slot in slots if owner == image_index]
        used[image_index] = len(local_slots)
        bits = bit_array[cursor : cursor + len(local_slots)]
        cursor += len(local_slots)
        embed_bits(image, local_slots, bits, salt, volume_id)
    return tuple(used)


def _extract_region(
    images: Sequence[np.ndarray],
    slots: Sequence[tuple[int, int]],
    salt: bytes,
    volume_id: bytes,
) -> bytes:
    bits = np.empty(len(slots), dtype=np.uint8)
    cursor = 0
    for image_index, image in enumerate(images):
        local_slots = [int(slot) for owner, slot in slots if owner == image_index]
        if local_slots:
            bits[cursor : cursor + len(local_slots)] = extract_bits(
                image, local_slots, len(local_slots), salt, volume_id
            )
            cursor += len(local_slots)
    if cursor != len(slots):
        raise DeniabilityError("region slot accounting failed")
    return np.packbits(bits).tobytes()


def pack(
    carriers: Sequence[np.ndarray],
    volume_a: bytes,
    volume_b: bytes | None,
    pass_a: str,
    pass_b: str | None,
    set_salt: bytes | None = None,
    flat_threshold: float = 20.0,
    kdf_params: KDFParams = DEFAULT_KDF,
) -> PackResult:
    """Embed one or two independently encrypted volumes into the carrier set."""

    if not volume_a:
        raise ValueError("volume A must not be empty")
    if volume_b is not None and not volume_b:
        raise ValueError("volume B must not be empty when supplied")
    if volume_b is not None:
        if not pass_b:
            raise ValueError("volume B requires a passphrase")
        if pass_b == pass_a:
            raise ValueError("volume passphrases must differ")
    if not carriers:
        raise DeniabilityError("at least one carrier is required")
    salt = set_salt if set_salt is not None else os.urandom(SET_SALT_SIZE)
    if len(salt) != SET_SALT_SIZE:
        raise ValueError("set salt must be 16 bytes")
    stego = [np.array(image, dtype=np.uint8, copy=True) for image in carriers]
    plan = build_plan(stego, salt, flat_threshold)
    salt_a = derive_volume_salt(salt, VOLUME_A)
    salt_b = derive_volume_salt(salt, VOLUME_B)
    sealed_a = _seal_volume(volume_a, pass_a, salt_a, VOLUME_A, plan.region_bytes, kdf_params)
    used_a = _embed_region(stego, plan.a_slots, sealed_a, salt_a, VOLUME_A)
    record_a = VolumeRecord("A", len(sealed_a) * 8, len(volume_a), salt_a)
    record_b = None
    used_b = (0,) * len(stego)
    if volume_b is not None:
        sealed_b = _seal_volume(
            volume_b, pass_b or "", salt_b, VOLUME_B, plan.region_bytes, kdf_params
        )
        used_b = _embed_region(stego, plan.b_slots, sealed_b, salt_b, VOLUME_B)
        record_b = VolumeRecord("B", len(sealed_b) * 8, len(volume_b), salt_b)
    else:
        # A single volume must not leave the reserved region visibly untouched: an observer would
        # count the changed pixels and learn that no second volume exists. Fill it with
        # unsealable random noise so one volume and one-volume-plus-padding look the same.
        filler = os.urandom(plan.region_bytes)
        used_b = _embed_region(stego, plan.b_slots, filler, salt_b, VOLUME_B)
    per_image_bits = tuple(a + b for a, b in zip(used_a, used_b, strict=True))
    return PackResult(
        images=tuple(stego),
        set_salt=salt,
        region_bits=plan.region_bits,
        per_image_bits=per_image_bits,
        volume_a=record_a,
        volume_b=record_b,
    )


def open_volume(
    carriers: Sequence[np.ndarray],
    set_salt: bytes,
    volume_id: bytes,
    passphrase: str,
    flat_threshold: float = 20.0,
    kdf_params: KDFParams = DEFAULT_KDF,
) -> bytes:
    if volume_id not in (VOLUME_A, VOLUME_B):
        raise ValueError("volume_id must be A or B")
    plan = build_plan(carriers, set_salt, flat_threshold)
    salt = derive_volume_salt(set_salt, volume_id)
    slots = plan.a_slots if volume_id == VOLUME_A else plan.b_slots
    sealed = _extract_region(carriers, slots, salt, volume_id)
    return _open_volume(sealed, passphrase, salt, volume_id, kdf_params)


def open_any(
    carriers: Sequence[np.ndarray],
    set_salt: bytes,
    passphrase: str,
    flat_threshold: float = 20.0,
    kdf_params: KDFParams = DEFAULT_KDF,
) -> tuple[bytes, str]:
    """Try both volumes and return the payload with its volume identifier."""

    failures: list[str] = []
    for volume_id in (VOLUME_B, VOLUME_A):
        try:
            payload = open_volume(
                carriers, set_salt, volume_id, passphrase, flat_threshold, kdf_params
            )
        except AuthenticationError as exc:
            failures.append(str(exc))
            continue
        return payload, volume_id.decode()
    raise AuthenticationError("no volume could be opened with that passphrase")
