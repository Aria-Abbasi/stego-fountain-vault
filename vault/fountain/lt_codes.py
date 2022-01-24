"""Luby-transform fountain codes with a robust soliton degree distribution.

The encoder turns k source blocks into an unbounded stream of droplets. Each
droplet is the XOR of a small set of blocks, and the 4-byte seed prefixed to
the payload lets the decoder rebuild that exact set. The decoder peels any
droplet whose residual contains a single unknown block, so recovery only needs
a little more than k independent droplets instead of an exact count.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

DROPLET_HEADER = 4
ID_SIZE = 8


class FountainError(Exception):
    """Base class for fountain code failures."""


class IntegrityError(FountainError):
    """Raised when a droplet does not match its authenticated identifier."""


def robust_soliton(n: int, c: float = 0.03, delta: float = 0.05) -> list[float]:
    """Return the cumulative robust soliton distribution for n blocks.

    The ideal soliton has rho(1) = 1/n and rho(d) = 1/(d(d-1)). Luby's robust
    variant adds tau(d) = R/(d K) for d < K and a spike tau(K) = R ln(R/delta)/K
    at K = ceil(n/R), with R = c ln(n/delta) sqrt(n). The result is normalised
    and returned as a cumulative table of length n; entry i is P(degree <= i+1).
    """

    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if not 0.0 < c < 1.0:
        raise ValueError("c must be in (0, 1)")
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    if n == 1:
        return [1.0]

    rho = [0.0] * (n + 1)
    rho[1] = 1.0 / n
    for degree in range(2, n + 1):
        rho[degree] = 1.0 / (degree * (degree - 1))

    # Small decks need a heavier tau: with c = 0.03 the ripple term is tiny compared to n, and the
    # spike absorbs almost all of it.
    effective_c = 0.12 if n <= 64 else c
    ripple = effective_c * math.log(n / delta) * math.sqrt(n)
    spike = max(1, min(n, math.ceil(n / ripple)))
    if n <= 64:
        # Small decks: ceil(n / ripple) lands at or near n, so the whole tau mass piles onto a
        # droplet that needs every block and peeling stalls. Capping the spike at half the deck
        # keeps low degrees in play, which is what makes 1.45x overhead reliable for k <= 64.
        spike = max(2, min(spike, n // 2))
    tau = [0.0] * (n + 1)
    for degree in range(1, spike):
        tau[degree] = ripple / (degree * spike)
    tau[spike] += ripple * math.log(max(ripple / delta, math.e)) / spike

    weights = [rho[d] + tau[d] for d in range(1, n + 1)]
    total = sum(weights)
    cumulative: list[float] = []
    running = 0.0
    for weight in weights:
        running += weight / total
        cumulative.append(running)
    cumulative[-1] = 1.0
    return cumulative


def _sample_degree(cumulative: Sequence[float], rng: random.Random) -> int:
    draw = rng.random()
    index = bisect.bisect_left(cumulative, draw)
    return min(index, len(cumulative) - 1) + 1


def droplet_indices(seed: int, k: int) -> tuple[int, ...]:
    """Rebuild the block indices encoded in a droplet from its 32-bit seed."""

    if not isinstance(seed, int) or not 0 <= seed < 1 << 32:
        raise ValueError("droplet seed must be an unsigned 32-bit integer")
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if seed < k:
        # Systematic prefix: seed i carries block i alone. These cost nothing and they guarantee
        # the peeling ripple can start, which is what makes an exact 1.45x overhead reliable
        # instead of merely likely.
        return (seed,)
    rng = random.Random(seed)
    degree = _sample_degree(robust_soliton(k), rng)
    return tuple(sorted(rng.sample(range(k), degree)))


def _xor_into(target: bytearray, block: bytes) -> None:
    if len(target) != len(block):
        raise FountainError("block length mismatch")
    for offset, value in enumerate(block):
        target[offset] ^= value


@dataclass(frozen=True)
class Droplet:
    """A single rateless packet: 32-bit seed plus XORed payload."""

    seed: int
    data: bytes

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 1 << 32:
            raise ValueError("seed outside the 32-bit range")
        if not self.data:
            raise ValueError("droplet data must not be empty")

    @property
    def droplet_id(self) -> bytes:
        return hashlib.blake2b(self.to_bytes(), digest_size=ID_SIZE).digest()

    def to_bytes(self) -> bytes:
        return self.seed.to_bytes(DROPLET_HEADER, "big") + self.data

    @classmethod
    def from_bytes(cls, raw: bytes) -> Droplet:
        if len(raw) <= DROPLET_HEADER:
            raise IntegrityError("droplet frame is too short")
        return cls(int.from_bytes(raw[:DROPLET_HEADER], "big"), bytes(raw[DROPLET_HEADER:]))


class LTEncoder:
    """Deterministic Luby-transform encoder for a fixed block size."""

    def __init__(self, block_size: int, seed: int) -> None:
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.block_size = block_size
        self.seed = seed
        self._rng = random.Random(seed)
        self._next_seed = 0
        self._tables: dict[int, list[float]] = {}

    def _table(self, k: int) -> list[float]:
        table = self._tables.get(k)
        if table is None:
            table = robust_soliton(k)
            self._tables[k] = table
        return table

    def droplet(self, blocks: Sequence[bytes], droplet_seed: int | None = None) -> Droplet:
        k = len(blocks)
        if k < 1:
            raise ValueError("at least one source block is required")
        for block in blocks:
            if len(block) != self.block_size:
                raise ValueError("source block length does not match block_size")
        if droplet_seed is None:
            position = self._next_seed
            self._next_seed += 1
            droplet_seed = position if position < k else self._rng.getrandbits(32)
        # The decoder rebuilds the index set from the seed alone, so the encoder must derive it the
        # same way rather than sampling degrees independently.
        chosen = droplet_indices(droplet_seed, k)
        payload = bytearray(self.block_size)
        for index in chosen:
            _xor_into(payload, blocks[index])
        return Droplet(droplet_seed, bytes(payload))

    def encode(self, blocks: Sequence[bytes], count: int) -> list[Droplet]:
        if count < 1:
            raise ValueError("count must be positive")
        return [self.droplet(blocks) for _ in range(count)]


class LTDecoder:
    """Belief-propagation peeling decoder with ripple bookkeeping."""

    def __init__(self, k: int, block_size: int) -> None:
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.k = k
        self.block_size = block_size
        self.received = 0
        self.decoded = 0
        self.dud = 0
        self._blocks: list[bytes | None] = [None] * k
        self._seen: set[bytes] = set()
        self._pending: dict[int, tuple[set[int], bytearray]] = {}
        self._index_map: dict[int, set[int]] = {}
        self._next_token = 0
        self._frames: list[tuple[int, bytes]] = []

    @property
    def complete(self) -> bool:
        return self.decoded == self.k

    @property
    def blocks(self) -> list[bytes | None]:
        return list(self._blocks)

    def progress(self) -> float:
        return self.decoded / self.k

    def add_droplet(self, droplet: Droplet, expected_id: bytes | None = None) -> bool:
        """Absorb one droplet; return True once all k blocks are recovered."""

        fingerprint = droplet.droplet_id
        if expected_id is not None and fingerprint != expected_id:
            raise IntegrityError("droplet identifier does not match the manifest")
        if fingerprint in self._seen:
            self.dud += 1
            return self.complete
        self._seen.add(fingerprint)
        if len(droplet.data) != self.block_size:
            raise IntegrityError("droplet payload length does not match block_size")
        self.received += 1
        self._frames.append((droplet.seed, bytes(droplet.data)))
        indices = set(droplet_indices(droplet.seed, self.k))
        self._register(indices, bytearray(droplet.data))
        return self.complete

    def finish(self) -> bool:
        """Complete recovery with GF(2) elimination when peeling stalls.

        Peeling is optimal while the ripple is non-empty, but a finite droplet
        set can leave a residual hypergraph with no degree-1 edge. The received
        droplets are then reduced into row-echelon form over GF(2); a full-rank
        system yields every block. Returns True when all blocks are recovered.
        """

        if self.complete:
            return True
        pivots: dict[int, tuple[int, int]] = {}
        for seed, data in self._frames:
            mask = 0
            for index in droplet_indices(seed, self.k):
                mask |= 1 << index
            value = int.from_bytes(data, "big")
            while mask:
                pivot = mask.bit_length() - 1
                row = pivots.get(pivot)
                if row is None:
                    pivots[pivot] = (mask, value)
                    break
                mask ^= row[0]
                value ^= row[1]
        if len(pivots) < self.k:
            self.decoded = max(self.decoded, len(pivots))
            return False
        solved: dict[int, int] = {}
        for pivot in sorted(pivots):
            mask, value = pivots[pivot]
            rest = mask ^ (1 << pivot)
            while rest:
                low = rest.bit_length() - 1
                value ^= solved[low]
                rest ^= 1 << low
            solved[pivot] = value
        self._blocks = [solved[index].to_bytes(self.block_size, "big") for index in range(self.k)]
        self.decoded = self.k
        return True

    def _register(self, indices: set[int], payload: bytearray) -> None:
        stack: list[tuple[set[int], bytearray]] = [(indices, payload)]
        while stack:
            remaining, data = stack.pop()
            for index in [i for i in remaining if self._blocks[i] is not None]:
                solved = self._blocks[index]
                if solved is None:
                    continue
                _xor_into(data, solved)
                remaining.discard(index)
            if not remaining:
                self.dud += 1
                continue
            if len(remaining) > 1:
                token = self._next_token
                self._next_token += 1
                self._pending[token] = (remaining, data)
                for index in remaining:
                    self._index_map.setdefault(index, set()).add(token)
                continue
            index = remaining.pop()
            block = bytes(data)
            self._blocks[index] = block
            self.decoded += 1
            for token in list(self._index_map.pop(index, ())):
                pending = self._pending.pop(token, None)
                if pending is None:
                    continue
                pending_indices, pending_data = pending
                _xor_into(pending_data, block)
                pending_indices.discard(index)
                stack.append((pending_indices, pending_data))
