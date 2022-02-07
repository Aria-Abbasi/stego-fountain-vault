"""Carrier-set container: durable manifest, fountain droplets, encode/decode.

The container stores a small JSON manifest next to the stego images. It records
the carrier order, a random set salt, and the written file digests, but never
the passphrases, volume count, or plaintext size. Each volume blob carries its
own fountain header inside the encrypted payload.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
import struct
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vault.crypto.kdf import (
    DEFAULT_KDF,
    KDFParams,
    validate_passphrase,
)
from vault.fountain.lt_codes import Droplet, FountainError, IntegrityError, LTDecoder, LTEncoder
from vault.metrics import image_metrics, psnr, ssim
from vault.stego import plausible_deniability as pd
from vault.stego.adaptive_lsb import (
    CapacityError,
    CapacityMap,
    capacity_map,
    read_carrier,
    write_carrier,
)

LOG = logging.getLogger("vault.container")

MANIFEST_NAME = "vault-manifest.json"
FORMAT_VERSION = 1
MAGIC = b"SFV1"
HEADER_LENGTH = struct.Struct(">H")
MAX_BLOCK_SIZE = 4096
MIN_BLOCK_SIZE = 16
MAX_PAYLOAD = 64 * 1024 * 1024
# Counts derived from MAX_PAYLOAD / MIN_BLOCK_SIZE, so building and parsing agree.
MAX_BLOCKS = MAX_PAYLOAD // MIN_BLOCK_SIZE
MAX_SIMULATED_DROPLETS = 200_000
METRIC_NAMES = ("psnr", "ssim", "chi-square")


class ContainerError(Exception):
    """Base class for container and manifest failures."""


class ManifestError(ContainerError):
    """Raised when a manifest is missing, malformed, or inconsistent."""


ENV_FILE = ".env"


def load_env_file(path: str | Path = ENV_FILE) -> dict[str, str]:
    """Read a dotenv file into os.environ without overriding exported values."""
    candidate = Path(path)
    loaded: dict[str, str] = {}
    if not candidate.is_file():
        return loaded
    for raw in candidate.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key or not key.replace("_", "").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


@dataclass(frozen=True)
class Settings:
    block_size: int = 256
    overhead: float = 1.45
    flat_threshold: float = 20.0
    kdf: KDFParams = DEFAULT_KDF
    max_upload_bytes: int = 8 * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        load_env_file()
        return cls(
            block_size=_env_int("VAULT_BLOCK_SIZE", 256, MIN_BLOCK_SIZE, MAX_BLOCK_SIZE),
            overhead=_env_float("VAULT_OVERHEAD", 1.45, 1.05, 8.0),
            flat_threshold=_env_float("VAULT_FLAT_THRESHOLD", 20.0, 0.0, 99.0),
            kdf=KDFParams(
                time_cost=_env_int("VAULT_KDF_TIME_COST", 3, 1, 32),
                memory_cost=_env_int("VAULT_KDF_MEMORY_KIB", 65536, 8, 4 * 1024 * 1024),
                parallelism=_env_int("VAULT_KDF_PARALLELISM", 2, 1, 64),
            ),
            max_upload_bytes=_env_int(
                "VAULT_MAX_UPLOAD_BYTES", 8 * 1024 * 1024, 1024, 256 * 1024 * 1024
            ),
        )


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ContainerError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ContainerError(f"{name} must be between {minimum} and {maximum}")
    return value


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ContainerError(f"{name} must be a number") from exc
    if not minimum <= value <= maximum:
        raise ContainerError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class CarrierRecord:
    name: str
    sha256: str
    width: int
    height: int
    capacity_bits: int
    bits_used: int
    droplets_embedded: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "capacity_bits": self.capacity_bits,
            "bits_used": self.bits_used,
            "droplets_embedded": self.droplets_embedded,
        }


@dataclass(frozen=True)
class Manifest:
    created_utc: str
    set_salt: str
    flat_threshold: float
    carriers: tuple[CarrierRecord, ...]

    def to_dict(self) -> dict:
        return {
            "format": FORMAT_VERSION,
            "created_utc": self.created_utc,
            "set_salt": self.set_salt,
            "flat_threshold": self.flat_threshold,
            "carriers": [record.to_dict() for record in self.carriers],
            "totals": {
                "capacity_bits": sum(record.capacity_bits for record in self.carriers),
                "bits_used": sum(record.bits_used for record in self.carriers),
            },
        }


@dataclass(frozen=True)
class EncodeResult:
    out_dir: Path
    manifest: Manifest
    psnr_db: tuple[float, ...]
    ssim: tuple[float, ...]
    droplets: tuple[int, int]


@dataclass(frozen=True)
class DecodeResult:
    payload: bytes
    volume_id: str
    carriers: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: Manifest) -> None:
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=".manifest-", delete=False
    )
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except Exception:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            LOG.debug("temporary manifest already removed")
        raise


def _strict_hex(value: object, length: int, field: str) -> str:
    if not isinstance(value, str) or len(value) != length * 2:
        raise ManifestError(f"manifest field {field} must be {length * 2} hex characters")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise ManifestError(f"manifest field {field} is not hexadecimal") from exc
    return value.lower()


def read_manifest(path: Path) -> Manifest:
    if not path.is_file():
        raise ManifestError(f"manifest not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError("manifest is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise ManifestError("manifest root must be an object")
    if raw.get("format") != FORMAT_VERSION:
        raise ManifestError("unsupported manifest format")
    created = raw.get("created_utc")
    if not isinstance(created, str):
        raise ManifestError("manifest created_utc must be text")
    try:
        datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ManifestError("manifest created_utc is not ISO-8601") from exc
    salt = _strict_hex(raw.get("set_salt"), pd.SET_SALT_SIZE, "set_salt")
    threshold = raw.get("flat_threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) < 100.0:
        raise ManifestError("manifest flat_threshold is invalid")
    carriers_raw = raw.get("carriers")
    if not isinstance(carriers_raw, list) or not carriers_raw:
        raise ManifestError("manifest must list at least one carrier")
    records: list[CarrierRecord] = []
    seen: set[str] = set()
    for entry in carriers_raw:
        if not isinstance(entry, dict):
            raise ManifestError("carrier entry must be an object")
        name = entry.get("name")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ManifestError("carrier name must be a bare filename")
        if name in seen:
            raise ManifestError(f"duplicate carrier name: {name}")
        seen.add(name)
        digest = _strict_hex(entry.get("sha256"), 32, f"carriers.{name}.sha256")
        width = entry.get("width")
        height = entry.get("height")
        capacity = entry.get("capacity_bits")
        bits = entry.get("bits_used")
        droplets = entry.get("droplets_embedded")
        for label, value, minimum in (
            ("width", width, 8),
            ("height", height, 8),
            ("capacity_bits", capacity, 1),
            ("bits_used", bits, 0),
            ("droplets_embedded", droplets, 0),
        ):
            if not isinstance(value, int) or value < minimum:
                raise ManifestError(f"carrier {name} field {label} is invalid")
        if bits > capacity:
            raise ManifestError(f"carrier {name} uses more bits than its capacity")
        records.append(
            CarrierRecord(name, digest, width, height, capacity, bits, droplets)
        )
    return Manifest(created, salt, float(threshold), tuple(records))


def load_images(records: Sequence[CarrierRecord], directory: Path) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    for record in records:
        path = directory / record.name
        if _sha256_file(path) != record.sha256:
            raise IntegrityError(f"carrier digest mismatch: {record.name}")
        image = read_carrier(path)
        if image.shape[1] != record.width or image.shape[0] != record.height:
            raise IntegrityError(f"carrier dimensions changed: {record.name}")
        images.append(image)
    return images


def _droplet_count(payload_bytes: int, block_size: int, overhead: float) -> int:
    """Droplets a volume of this size would carry, using the same formula as _header_bytes."""
    k = max(1, math.ceil(payload_bytes / block_size))
    return max(math.ceil(k * overhead), k + 16)


def _header_bytes(payload: bytes, block_size: int, overhead: float) -> tuple[dict, bytes]:
    k = max(1, math.ceil(len(payload) / block_size))
    padded = payload + bytes(k * block_size - len(payload))
    blocks = [padded[index * block_size : (index + 1) * block_size] for index in range(k)]
    count = max(math.ceil(k * overhead), k + 16)
    encoder = LTEncoder(block_size, secrets.randbits(32))
    droplets = encoder.encode(blocks, count)
    stream = b"".join(droplet.to_bytes() for droplet in droplets)
    header = {
        "version": FORMAT_VERSION,
        "k": k,
        "block_size": block_size,
        "payload_len": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "droplet_count": count,
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
    }
    return header, stream


def build_volume(payload: bytes, block_size: int, overhead: float) -> bytes:
    if not payload:
        raise ValueError("payload must not be empty")
    if len(payload) > MAX_PAYLOAD:
        raise CapacityError("payload exceeds the 64 MiB container limit")
    if not MIN_BLOCK_SIZE <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError(f"block_size must be between {MIN_BLOCK_SIZE} and {MAX_BLOCK_SIZE}")
    if not 1.05 <= overhead <= 8.0:
        raise ValueError("overhead must be between 1.05 and 8.0")
    header, stream = _header_bytes(payload, block_size, overhead)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(encoded) > 65535:
        raise ContainerError("volume header is too large")
    return MAGIC + HEADER_LENGTH.pack(len(encoded)) + encoded + stream


def parse_volume(blob: bytes) -> bytes:
    if not blob.startswith(MAGIC):
        raise ContainerError("volume payload has no fountain header")
    if len(blob) < len(MAGIC) + HEADER_LENGTH.size:
        raise ContainerError("volume payload is truncated")
    (header_length,) = HEADER_LENGTH.unpack(blob[len(MAGIC) : len(MAGIC) + HEADER_LENGTH.size])
    start = len(MAGIC) + HEADER_LENGTH.size
    header_end = start + header_length
    if header_end > len(blob):
        raise ContainerError("volume header length exceeds the payload")
    try:
        header = json.loads(blob[start:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContainerError("volume header is not valid JSON") from exc
    if not isinstance(header, dict) or header.get("version") != FORMAT_VERSION:
        raise ContainerError("unsupported volume header version")
    k = header.get("k")
    block_size = header.get("block_size")
    payload_len = header.get("payload_len")
    droplet_count = header.get("droplet_count")
    if (
        not isinstance(k, int)
        or not 1 <= k <= MAX_BLOCKS
        or not isinstance(block_size, int)
        or not MIN_BLOCK_SIZE <= block_size <= MAX_BLOCK_SIZE
        or not isinstance(payload_len, int)
        or not 0 <= payload_len <= k * block_size
        or not isinstance(droplet_count, int)
        or droplet_count < k
    ):
        raise ContainerError("volume header fields are out of range")
    stream = blob[header_end:]
    if len(stream) != droplet_count * (4 + block_size):
        raise ContainerError("droplet stream length does not match the header")
    if hashlib.sha256(stream).hexdigest() != header.get("stream_sha256"):
        raise IntegrityError("droplet stream integrity check failed")
    decoder = LTDecoder(k, block_size)
    frame_size = 4 + block_size
    for offset in range(0, len(stream), frame_size):
        decoder.add_droplet(Droplet.from_bytes(stream[offset : offset + frame_size]))
    if not decoder.finish():
        raise FountainError("not enough droplets to reconstruct the payload")
    blocks = decoder.blocks
    if any(block is None for block in blocks):
        raise FountainError("fountain decoder returned incomplete blocks")
    payload = b"".join(block for block in blocks if block is not None)[:payload_len]
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise IntegrityError("payload integrity check failed")
    return payload


def _droplet_allocation(bits: Sequence[int], total: int) -> tuple[int, ...]:
    if not bits:
        return ()
    total_bits = sum(bits)
    if total_bits == 0:
        return tuple(0 for _ in bits)
    allocation = [int(round(total * value / total_bits)) for value in bits]
    difference = total - sum(allocation)
    allocation[-1] += difference
    return tuple(max(0, value) for value in allocation)


def encode(
    payload: bytes,
    passphrase: str,
    carrier_paths: Sequence[str | Path],
    out_dir: str | Path,
    decoy: bytes | None = None,
    decoy_passphrase: str | None = None,
    settings: Settings | None = None,
    block_size: int | None = None,
    overhead: float | None = None,
    flat_threshold: float | None = None,
    set_salt: bytes | None = None,
) -> EncodeResult:
    settings = settings or Settings.from_env()
    block = block_size if block_size is not None else settings.block_size
    factor = overhead if overhead is not None else settings.overhead
    threshold = flat_threshold if flat_threshold is not None else settings.flat_threshold
    validate_passphrase(passphrase)
    if decoy is not None:
        if not decoy_passphrase:
            raise ContainerError("a decoy requires a second passphrase")
        validate_passphrase(decoy_passphrase)
        if decoy_passphrase == passphrase:
            raise ContainerError("decoy passphrase must differ from the primary passphrase")
    paths = [Path(path) for path in carrier_paths]
    if not paths:
        raise ContainerError("at least one carrier is required")
    names = [path.name for path in paths]
    if len(set(names)) != len(names):
        raise ContainerError("carrier filenames must be unique")
    originals = [read_carrier(path) for path in paths]
    volume_a = build_volume(payload, block, factor)
    volume_b = build_volume(decoy, block, factor) if decoy is not None else None
    packed = pd.pack(
        originals,
        volume_a,
        volume_b,
        passphrase,
        decoy_passphrase,
        set_salt=set_salt,
        flat_threshold=threshold,
        kdf_params=settings.kdf,
    )
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for record_name, image in zip(names, packed.images, strict=True):
        target = destination / record_name
        write_carrier(image, target)
        reloaded = read_carrier(target)
        if not np.array_equal(reloaded, image):
            raise ContainerError(f"lossless round-trip failed for {record_name}")
        written.append(target)
    header_a = _read_header(volume_a)
    header_b = _read_header(volume_b) if volume_b is not None else None
    total_droplets = int(header_a["droplet_count"])
    if header_b is not None:
        total_droplets += int(header_b["droplet_count"])
    else:
        # A single-volume pack still fills the reserved region, so record the droplets a second
        # volume of the same plaintext size would have taken, using the effective block size and
        # overhead rather than the defaults. Without this the manifest's droplet count reveals how
        # many volumes exist.
        total_droplets += _droplet_count(len(payload), block, factor)
    capacities = [capacity_map(image, threshold).capacity_bits for image in originals]
    allocation = _droplet_allocation(packed.per_image_bits, total_droplets)
    records = []
    for index, path in enumerate(written):
        image = packed.images[index]
        records.append(
            CarrierRecord(
                name=path.name,
                sha256=_sha256_file(path),
                width=image.shape[1],
                height=image.shape[0],
                capacity_bits=capacities[index],
                bits_used=packed.per_image_bits[index],
                droplets_embedded=allocation[index],
            )
        )
    manifest = Manifest(
        created_utc=_utc_now(),
        set_salt=packed.set_salt.hex(),
        flat_threshold=threshold,
        carriers=tuple(records),
    )
    write_manifest(destination / MANIFEST_NAME, manifest)
    psnr_values = tuple(
        psnr(original, stego) for original, stego in zip(originals, packed.images, strict=True)
    )
    ssim_values = tuple(
        ssim(original, stego) for original, stego in zip(originals, packed.images, strict=True)
    )
    LOG.info(
        "encoded %d carrier(s), %d bits used, %d droplets",
        len(records),
        sum(packed.per_image_bits),
        total_droplets,
    )
    return EncodeResult(
        out_dir=destination,
        manifest=manifest,
        psnr_db=psnr_values,
        ssim=ssim_values,
        droplets=(int(header_a["droplet_count"]), int(header_b["droplet_count"]) if header_b else 0),
    )


def _read_header(blob: bytes) -> dict:
    (header_length,) = HEADER_LENGTH.unpack(blob[len(MAGIC) : len(MAGIC) + HEADER_LENGTH.size])
    start = len(MAGIC) + HEADER_LENGTH.size
    return json.loads(blob[start : start + header_length].decode("utf-8"))


def _resolve_directory(carrier_paths: Sequence[str | Path]) -> Path:
    paths = [Path(path) for path in carrier_paths]
    if not paths:
        raise ContainerError("at least one carrier path is required")
    if len(paths) == 1 and paths[0].is_dir():
        directory = paths[0]
    else:
        directory = paths[0].parent
    if not directory.is_dir():
        raise ContainerError(f"carrier directory not found: {directory}")
    return directory


def decode(
    carrier_paths: Sequence[str | Path],
    passphrase: str,
    settings: Settings | None = None,
    manifest_name: str = MANIFEST_NAME,
) -> DecodeResult:
    settings = settings or Settings.from_env()
    validate_passphrase(passphrase)
    directory = _resolve_directory(carrier_paths)
    manifest_path = directory / manifest_name
    manifest = read_manifest(manifest_path)
    provided = [Path(path) for path in carrier_paths if not Path(path).is_dir()]
    names = {record.name for record in manifest.carriers}
    if provided:
        unexpected = [path.name for path in provided if path.name not in names]
        if unexpected:
            raise ManifestError(f"carrier not listed in the manifest: {unexpected[0]}")
    images = load_images(manifest.carriers, directory)
    blob, volume_id = pd.open_any(
        images,
        bytes.fromhex(manifest.set_salt),
        passphrase,
        flat_threshold=manifest.flat_threshold,
        kdf_params=settings.kdf,
    )
    payload = parse_volume(blob)
    return DecodeResult(payload=payload, volume_id=volume_id, carriers=len(images))


def analyse_images(
    images: Sequence[np.ndarray],
    names: Sequence[str],
    metrics: Sequence[str] = METRIC_NAMES,
    references: Sequence[np.ndarray] | None = None,
    flat_threshold: float = 20.0,
) -> dict:
    requested = tuple(dict.fromkeys(metrics))
    unknown = [name for name in requested if name not in METRIC_NAMES]
    if unknown:
        raise ValueError(f"unknown metric: {unknown[0]}")
    if references is not None and len(references) != len(images):
        raise ValueError("reference count must match carrier count")
    rows = []
    for index, (name, image) in enumerate(zip(names, images, strict=True)):
        capacity: CapacityMap = capacity_map(image, flat_threshold)
        row = {
            "name": name,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "capacity_bits": capacity.capacity_bits,
            "eligible_ratio": round(capacity.eligible_ratio, 4),
        }
        report = image_metrics(image)
        row["lsb_entropy"] = round(report["lsb_entropy"], 4)
        if "chi-square" in requested:
            row["chi_square"] = {
                "statistic": round(report["statistic"], 4),
                "degrees_of_freedom": report["degrees_of_freedom"],
                "p_value": round(report["p_value"], 4),
            }
        if references is not None:
            reference = references[index]
            if "psnr" in requested:
                score = psnr(reference, image)
                row["psnr_db"] = score if math.isfinite(score) else None
            if "ssim" in requested:
                row["ssim"] = round(ssim(reference, image), 4)
        else:
            # A distortion metric needs an original. Report the omission instead of silently
            # dropping a metric the caller asked for.
            missing = [name for name in ("psnr", "ssim") if name in requested]
            for name in missing:
                row["psnr_db" if name == "psnr" else "ssim"] = None
            if missing:
                row["unavailable"] = {
                    "metrics": missing,
                    "reason": "a reference image is required for distortion metrics",
                }
        rows.append(row)
    return {
        "images": rows,
        "totals": {
            "carriers": len(rows),
            "capacity_bits": sum(row["capacity_bits"] for row in rows),
            "mean_lsb_entropy": round(
                sum(row["lsb_entropy"] for row in rows) / max(1, len(rows)), 4
            ),
        },
        "metrics": list(requested),
    }


def analyse(
    carrier_paths: Sequence[str | Path],
    metrics: Sequence[str] = METRIC_NAMES,
    reference_paths: Sequence[str | Path] | None = None,
    flat_threshold: float = 20.0,
) -> dict:
    paths = [Path(path) for path in carrier_paths]
    images = [read_carrier(path) for path in paths]
    references = [read_carrier(path) for path in reference_paths] if reference_paths else None
    return analyse_images(
        images,
        [path.name for path in paths],
        metrics,
        references,
        flat_threshold,
    )


def simulate(
    k: int = 64,
    drop: float = 0.40,
    seed: int = 7,
    overhead: float = 1.45,
    block_size: int = 32,
) -> dict:
    if not 1 <= k <= 5000:
        raise ValueError("k must be between 1 and 5000")
    if not 0.0 <= drop < 1.0:
        raise ValueError("drop must be in [0, 1)")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not 1.05 <= overhead <= 8.0:
        raise ValueError("overhead must be between 1.05 and 8.0")
    if not MIN_BLOCK_SIZE <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError("block_size is out of range")
    source = np.random.default_rng(seed)
    raw = source.integers(0, 256, size=k * block_size, dtype=np.uint8).tobytes()
    blocks = [raw[index * block_size : (index + 1) * block_size] for index in range(k)]
    survival = math.ceil(k * overhead / max(1e-9, 1.0 - drop) * 1.05)
    count = max(math.ceil(k * overhead), survival, k + 16)
    if count > MAX_SIMULATED_DROPLETS:
        raise ValueError(
            f"simulation would materialise {count} droplets; the cap is {MAX_SIMULATED_DROPLETS}"
        )
    encoder = LTEncoder(block_size, seed)
    droplets = encoder.encode(blocks, count)
    order = list(range(count))
    source.shuffle(order)
    keep = sorted(order[: max(0, count - int(round(drop * count)))])
    decoder = LTDecoder(k, block_size)
    for index in keep:
        decoder.add_droplet(droplets[index])
    complete = decoder.finish()
    return {
        "seed": seed,
        "k": k,
        "block_size": block_size,
        "droplets_sent": count,
        "droplets_received": len(keep),
        "droplets_dropped": count - len(keep),
        "decoded_blocks": decoder.decoded,
        "progress": round(decoder.progress(), 4),
        "dud": decoder.dud,
        "complete": complete,
    }
