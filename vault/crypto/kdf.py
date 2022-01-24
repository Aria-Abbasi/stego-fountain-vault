"""Argon2id key derivation with HKDF separation and ChaCha20-Poly1305 sealing."""

from __future__ import annotations

import os
from dataclasses import dataclass

from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SALT_SIZE = 16
NONCE_SIZE = 12
TAG_SIZE = 16
KEY_SIZE = 32
MIN_PASSPHRASE = 8
HKDF_INFO = b"stego-fountain-vault/aead/v1"


class CryptoError(Exception):
    """Base class for cryptographic failures."""


class AuthenticationError(CryptoError):
    """Raised when an AEAD tag does not verify (wrong passphrase or corruption)."""


class KDFError(CryptoError):
    """Raised when key derivation parameters or inputs are invalid."""


@dataclass(frozen=True)
class KDFParams:
    time_cost: int = 3
    memory_cost: int = 65536
    parallelism: int = 2
    hash_len: int = 32

    def __post_init__(self) -> None:
        if self.time_cost < 1:
            raise ValueError("time_cost must be at least 1")
        if self.memory_cost < 8:
            raise ValueError("memory_cost must be at least 8 KiB")
        if self.parallelism < 1:
            raise ValueError("parallelism must be at least 1")
        if self.hash_len < 16:
            raise ValueError("hash_len must be at least 16 bytes")

    def to_dict(self) -> dict[str, int]:
        return {
            "time_cost": self.time_cost,
            "memory_cost": self.memory_cost,
            "parallelism": self.parallelism,
            "hash_len": self.hash_len,
        }


DEFAULT_KDF = KDFParams()


def validate_passphrase(passphrase: str) -> None:
    if not isinstance(passphrase, str):
        raise KDFError("passphrase must be text")
    if len(passphrase) < MIN_PASSPHRASE:
        raise KDFError(f"passphrase must contain at least {MIN_PASSPHRASE} characters")


def derive_key(
    passphrase: str,
    salt: bytes,
    params: KDFParams = DEFAULT_KDF,
) -> bytes:
    """Derive a 32-byte AEAD key with Argon2id followed by HKDF-SHA256."""

    validate_passphrase(passphrase)
    if not isinstance(salt, (bytes, bytearray)) or len(salt) != SALT_SIZE:
        raise KDFError(f"salt must be exactly {SALT_SIZE} bytes")
    if not isinstance(params, KDFParams):
        raise KDFError("params must be a KDFParams instance")
    try:
        master = hash_secret_raw(
            secret=passphrase.encode("utf-8"),
            salt=bytes(salt),
            time_cost=params.time_cost,
            memory_cost=params.memory_cost,
            parallelism=params.parallelism,
            hash_len=params.hash_len,
            type=Type.ID,
        )
    except Exception as exc:
        raise KDFError("Argon2id derivation failed") from exc
    return HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_SIZE,
        salt=None,
        info=HKDF_INFO,
    ).derive(master)


def encrypt(key: bytes, plaintext: bytes, associated_data: bytes = b"") -> bytes:
    if len(key) != KEY_SIZE:
        raise CryptoError("AEAD key must be 32 bytes")
    nonce = os.urandom(NONCE_SIZE)
    ciphertext = ChaCha20Poly1305(key).encrypt(nonce, bytes(plaintext), associated_data)
    return nonce + ciphertext


def decrypt(key: bytes, blob: bytes, associated_data: bytes = b"") -> bytes:
    if len(key) != KEY_SIZE:
        raise CryptoError("AEAD key must be 32 bytes")
    if len(blob) < NONCE_SIZE + TAG_SIZE:
        raise AuthenticationError("sealed blob is truncated")
    try:
        return ChaCha20Poly1305(key).decrypt(
            blob[:NONCE_SIZE], blob[NONCE_SIZE:], associated_data
        )
    except InvalidTag as exc:
        raise AuthenticationError("incorrect passphrase or corrupted volume") from exc


def seal(
    plaintext: bytes,
    passphrase: str,
    salt: bytes,
    params: KDFParams = DEFAULT_KDF,
    associated_data: bytes = b"",
) -> bytes:
    """Derive the key for the salt and return nonce || ciphertext || tag."""

    return encrypt(derive_key(passphrase, salt, params), plaintext, associated_data)


def open_sealed(
    blob: bytes,
    passphrase: str,
    salt: bytes,
    params: KDFParams = DEFAULT_KDF,
    associated_data: bytes = b"",
) -> bytes:
    return decrypt(derive_key(passphrase, salt, params), blob, associated_data)
