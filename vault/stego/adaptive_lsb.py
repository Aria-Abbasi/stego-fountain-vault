"""Edge-aware LSB embedding for PNG and lossless WebP carriers.

Eligible positions are picked by Sobel energy over 8x8 blocks, then visited in
a passphrase-derived permutation. One payload bit lands in each chosen channel
LSB, optionally inverted by a keystream flip so the written plane stays close
to a fair coin toss. JPEG carriers are rejected: their lossy transform destroys
the low bit plane.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

BLOCK = 8
CHANNELS = 3
JPEG_MAGIC = b"\xff\xd8\xff"
LOSSLESS_SUFFIXES = {".png": "PNG", ".webp": "WEBP"}


class StegoError(Exception):
    """Base class for embedding failures."""


class CarrierFormatError(StegoError):
    """Raised for JPEG, animated, or otherwise unsupported carriers."""


class CapacityError(StegoError):
    """Raised when a payload does not fit in the eligible capacity."""


@dataclass(frozen=True)
class CapacityMap:
    block_scores: np.ndarray
    mask: np.ndarray
    capacity_bits: int
    threshold: float
    eligible_ratio: float


def image_from_bytes(data: bytes) -> np.ndarray:
    if data.startswith(JPEG_MAGIC):
        raise CarrierFormatError("JPEG carriers are lossy and cannot hold LSB payloads")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in {"PNG", "WEBP"}:
                raise CarrierFormatError(f"unsupported carrier format: {opened.format}")
            if getattr(opened, "is_animated", False):
                raise CarrierFormatError("animated carriers are not supported")
            image = opened.convert("RGBA") if opened.mode == "RGBA" else opened.convert("RGB")
            return np.array(image, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise CarrierFormatError("carrier is not a decodable image") from exc
    except CarrierFormatError:
        raise
    except Exception as exc:
        raise CarrierFormatError("carrier could not be decoded") from exc


def read_carrier(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() in {".jpg", ".jpeg"}:
        raise CarrierFormatError(f"JPEG carrier rejected: {source.name}")
    if not source.is_file():
        raise CarrierFormatError(f"carrier not found: {source}")
    return image_from_bytes(source.read_bytes())


def write_carrier(image: np.ndarray, path: str | Path) -> None:
    destination = Path(path)
    fmt = LOSSLESS_SUFFIXES.get(destination.suffix.lower())
    if fmt is None:
        raise CarrierFormatError("carriers must be written as .png or .webp")
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    pil = Image.fromarray(array)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "WEBP":
        pil.save(destination, format="WEBP", lossless=True, quality=100, method=6)
    else:
        pil.save(destination, format="PNG", optimize=False)


def _luma(image: np.ndarray) -> np.ndarray:
    rgb = image[:, :, :3].astype(np.float64)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _sobel(luma: np.ndarray) -> np.ndarray:
    padded = np.pad(luma, 1, mode="edge")
    gx = (padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]) - (
        padded[:-2, :-2] + 2.0 * padded[1:-1, :-2] + padded[2:, :-2]
    )
    gy = (padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]) - (
        padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:]
    )
    return np.sqrt(gx * gx + gy * gy)


def capacity_map(image: np.ndarray, flat_threshold: float = 20.0) -> CapacityMap:
    """Score 8x8 blocks by Sobel energy and drop the flattest percentile."""

    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise CarrierFormatError("carrier must be an RGB or RGBA array")
    if not 0.0 <= flat_threshold < 100.0:
        raise ValueError("flat_threshold must be a percentile in [0, 100)")
    height, width = image.shape[:2]
    blocks_y, blocks_x = height // BLOCK, width // BLOCK
    if blocks_y == 0 or blocks_x == 0:
        raise CarrierFormatError("carrier must be at least 8x8 pixels")
    work = (image[:, :, :3] & 0xFE).astype(np.float64)
    energy = _sobel(_luma(work))
    energy = energy[: blocks_y * BLOCK, : blocks_x * BLOCK]
    scores = energy.reshape(blocks_y, BLOCK, blocks_x, BLOCK).mean(axis=(1, 3))
    threshold = float(np.percentile(scores, flat_threshold)) if flat_threshold > 0 else 0.0
    mask = scores > threshold
    if not mask.any():
        flat_index = int(np.argmax(scores))
        mask.reshape(-1)[flat_index] = True
    eligible = int(mask.sum())
    return CapacityMap(
        block_scores=scores,
        mask=mask,
        capacity_bits=eligible * BLOCK * BLOCK * CHANNELS,
        threshold=threshold,
        eligible_ratio=eligible / float(mask.size),
    )


def _slot_seed(salt: bytes, volume_id: bytes, purpose: bytes) -> int:
    digest = hashlib.blake2b(bytes(salt) + bytes(volume_id) + purpose, digest_size=8).digest()
    return int.from_bytes(digest, "big")


def slots_for_image(
    image: np.ndarray,
    salt: bytes,
    volume_id: bytes,
    flat_threshold: float = 20.0,
) -> np.ndarray:
    """Return every eligible slot in passphrase-derived permutation order."""

    capacity = capacity_map(image, flat_threshold)
    height, width = image.shape[:2]
    eligible_blocks = np.flatnonzero(capacity.mask.reshape(-1))
    blocks_x = capacity.mask.shape[1]
    base_y = (eligible_blocks // blocks_x) * BLOCK
    base_x = (eligible_blocks % blocks_x) * BLOCK
    offsets_y, offsets_x = np.meshgrid(np.arange(BLOCK), np.arange(BLOCK), indexing="ij")
    ys = (base_y[:, None, None] + offsets_y[None, :, :]).reshape(-1)
    xs = (base_x[:, None, None] + offsets_x[None, :, :]).reshape(-1)
    pixels = ys * width + xs
    slots = (pixels[:, None] * CHANNELS + np.arange(CHANNELS)[None, :]).reshape(-1)
    slots = slots[slots < height * width * CHANNELS]
    rng = np.random.default_rng(_slot_seed(salt, volume_id, b"slots"))
    return rng.permutation(slots)


def _coordinates(flat_slot: int, width: int) -> tuple[int, int, int]:
    pixel, channel = divmod(int(flat_slot), CHANNELS)
    y, x = divmod(pixel, width)
    return y, x, channel


def _flip_bits(salt: bytes, volume_id: bytes, count: int) -> np.ndarray:
    rng = np.random.default_rng(_slot_seed(salt, volume_id, b"flips"))
    return rng.integers(0, 2, size=count, dtype=np.uint8)


def embed_bits(
    image: np.ndarray,
    slots: Sequence[int],
    bits: np.ndarray,
    salt: bytes,
    volume_id: bytes,
) -> int:
    """Write bits into ordered slots; returns the number of slots written."""

    bit_array = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if bit_array.size > len(slots):
        raise CapacityError("payload needs more slots than the region provides")
    if image.ndim != 3:
        raise CarrierFormatError("carrier must be a three-dimensional array")
    height, width = image.shape[:2]
    flips = _flip_bits(salt, volume_id, bit_array.size)
    targets = bit_array ^ flips
    written = 0
    for offset, (slot, target) in enumerate(zip(slots, targets, strict=False)):
        y, x, channel = _coordinates(slot, width)
        if y >= height:
            continue
        current = image[y, x, channel] & 0x01
        if current != int(target):
            image[y, x, channel] = (image[y, x, channel] & 0xFE) | int(target)
        written = offset + 1
    return written


def extract_bits(
    image: np.ndarray,
    slots: Sequence[int],
    count: int,
    salt: bytes,
    volume_id: bytes,
) -> np.ndarray:
    """Read count bits from ordered slots, undoing the per-slot flip mask."""

    if count > len(slots):
        raise CapacityError("requested bit count exceeds the region")
    height, width = image.shape[:2]
    observed = np.empty(count, dtype=np.uint8)
    for offset in range(count):
        y, x, channel = _coordinates(slots[offset], width)
        if y >= height:
            raise CapacityError("slot coordinates fall outside the carrier")
        observed[offset] = image[y, x, channel] & 0x01
    return observed ^ _flip_bits(salt, volume_id, count)


def capacity_bits(images: Sequence[np.ndarray], flat_threshold: float = 20.0) -> int:
    return sum(capacity_map(image, flat_threshold).capacity_bits for image in images)
