# Stego Fountain Vault

Stego Fountain Vault hides an encrypted file inside a *set* of ordinary-looking PNG or
lossless WebP images. The payload is cut into blocks, expanded into a rateless stream of
Luby-transform droplets, encrypted with ChaCha20-Poly1305, and written into the low bit
planes of textured 8x8 blocks. A second passphrase opens a second, independent volume in
the same carriers. Neither passphrase proves that the other volume exists.

The repository is a complete command-line tool and a JSON HTTP service. There is no
browser dashboard in this build: the analysis surface is the `analyze` CLI command and
the `POST /api/analyze` endpoint, which return the same metrics JSON.

## Why this exists

A single stego image has two weaknesses: the embedder and the extractor must agree on an
exact bit count, and one modified image is easy to isolate. Spreading a rateless payload
over a carrier set fixes the first problem (any sufficiently large droplet subset
reconstructs the file) and raises the cost of the second: an attacker must identify and
collect roughly 1.4x the minimum number of droplets, across several images, before any
ciphertext is even complete. The ciphertext is useless without the passphrase.

## Pipeline

```mermaid
flowchart LR
    P[payload file] --> B[split into k blocks]
    B --> L[LT encoder: m droplets]
    L --> H[volume header]
    W[passphrase] --> K[Argon2id + HKDF]
    H --> K
    K --> C[ChaCha20-Poly1305]
    C --> F[bit stream + per-slot flips]
    I[carrier images] --> S[Sobel 8x8 capacity map]
    S --> Q[passphrase-derived slot permutation]
    F --> Q
    Q --> E[LSB embed in eligible blocks]
    E --> O[stego PNG / WebP set]
    O --> M[manifest: set salt, carrier order, digests]
```

Decoding reverses the diagram: verify the manifest digests, rebuild the capacity map
(the Sobel score ignores LSBs, so it is stable across embedding), read each volume's
fixed-size slot region, authenticate it, unseal the fountain header, and peel droplets
until the source blocks are recovered.

## Fountain codes

For `k` source blocks the ideal soliton is

```
rho(1) = 1/k
rho(d) = 1 / (d * (d - 1))        for d = 2 .. k
```

Luby's robust variant adds a ripple term. With tuning constants `c = 0.12` for
`k <= 64` (`0.03` above that) and `delta = 0.05`. The heavier small-deck ripple, plus capping
`K` at `k/2`, is what makes a 1.45x overhead reliable for k = 8; with the textbook `c = 0.03` the
spike lands at `K = k` and peeling stalls:

```
R = c * ln(k / delta) * sqrt(k)
K = ceil(k / R)
tau(d) = R / (d * K)              for 1 <= d < K
tau(K) = R * ln(R / delta) / K
mu(d)  = (rho(d) + tau(d)) / Z    with Z = sum(rho + tau)
```

`robust_soliton(k)` returns the normalised cumulative table. The encoder draws a degree
from it, samples that many distinct block indices with a PRNG seeded by a 32-bit droplet
seed, and XORs the blocks. The four-byte seed is prefixed to the droplet, so the decoder
regenerates the same index set. A droplet identifier is `blake2b(frame)[:8]`; duplicate
frames are ignored and a mismatched expected identifier raises `IntegrityError`.

The decoder is a belief-propagation peeler with a ripple bookkeeping map. Peeling is fast
while the ripple is non-empty, but a finite droplet set can leave a residual hypergraph
with no degree-1 edge. `LTDecoder.finish()` therefore reduces every received droplet into
row-echelon form over GF(2); if the system has full rank it reconstructs all blocks.
This keeps the decoder correct at low overhead and after heavy loss without changing the
on-the-wire droplet format.

Expected overhead: the robust soliton needs about `k(1 + epsilon)` droplets, and the
implementation adds a floor of `k + 16` droplets for small payloads where the asymptotic
bound is weak. The default container overhead is 1.45x. A 40% erasure test uses 2.6x
droplets, leaving about 1.56k droplets after loss.

## Adaptive LSB embedding

`capacity_map(image)` computes a Sobel gradient magnitude on the luminance plane after
clearing every LSB. Clearing is important: the ranking must not change after embedding, or
the decoder would read different slots than the encoder wrote. Magnitudes are averaged
over 8x8 blocks. Blocks at or below the requested percentile (default 20) are excluded, so
sky, walls, and other flat regions never carry bits. The remaining blocks contribute
`64 * 3` usable slots each (one bit per RGB channel per pixel).

Slots are visited in a permutation seeded by
`blake2b(passphrase_salt || volume_id || "slots")`, never in raster order. Every written
bit is XORed with a per-slot flip bit from a second keystream before it reaches the LSB,
and the decoder XORs the same mask back. This keeps the written plane near a fair coin toss
even when the ciphertext is not, without changing the recovered payload.

Both PNG and lossless WebP are supported. JPEG is rejected with `CarrierFormatError`:
lossy recompression rewrites every block and destroys the payload. Animated images are
rejected for the same reason.

Quality guards in the test suite require PSNR >= 42 dB and SSIM >= 0.985 for a 256x256
carrier at 0.4 bits per pixel. The SSIM implementation uses an 8x8 Gaussian window
(sigma 1.5) with separable reflection padding and biased window variances, documented in
`vault/metrics.py`.

## Plausible deniability

All eligible slots are split by a fixed rule. Volume B takes the first 45% of its own
permutation. Volume A walks its permutation, skips every slot already claimed by B, and
takes the next free slots until it also owns 45% of the eligible space. B always wins a
tie, and A's region is sparse in the same places B is dense. The regions are disjoint by
construction.

Each volume is sealed independently:

```
salt      = blake2b(set_salt || "/salt/" || volume_id)[:16]
key       = HKDF-SHA256(Argon2id(passphrase, salt, t=3, m=64 MiB, p=2))
plaintext = u32(payload_length) || payload || random padding
blob      = nonce(12) || ChaCha20-Poly1305(key, plaintext, aad=volume_id)
```

The region size is byte aligned and identical for both volumes, so the blob length never
reveals the payload length. There is no plaintext header and no length prefix outside the
ciphertext: the decoder reads the fixed region, attempts AEAD open with the supplied
passphrase, and treats an authentication failure as "wrong passphrase". Opening with pass
A recovers A and fails authentication for B; opening with pass B recovers B. The tests
exercise both orders and both directions.

The per-set random salt lives in `vault-manifest.json` next to the images. The manifest is
an out-of-band transfer channel: it can be sent separately, embedded in an existing
message, or reconstructed if the same salt is remembered. It never contains a passphrase,
a plaintext digest, or a volume count.

## Container format

`vault/container.py` turns a payload into a durable directory:

```
out/
  one.png            stego carrier, input basename preserved (encode is randomised, so two
                     runs of the same payload do not produce identical bytes)
  carrier-1.webp
  vault-manifest.json      order, set salt, dimensions, capacity, digests
```

The manifest is written atomically (temporary file, fsync, rename) and parsed strictly:
version, ISO timestamp, 16-byte hex salt, bare filenames, 64-hex digests, non-negative
bit counts. Decoding verifies every file digest and every dimension before reading a bit.
Inside each encrypted volume the fountain header records `k`, block size, payload length,
payload SHA-256, droplet count, and a SHA-256 of the droplet stream, so a corrupted frame
fails before the fountain decoder sees it.

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. Hide a file in two PNG carriers. Passphrases come from stdin, never argv.
.venv/bin/python cli.py encode --carriers img/one.png --carriers img/two.png --in secret.bin --out-dir ./stego --passphrase-stdin

# 2. Recover it.
.venv/bin/python cli.py decode --carriers stego/one.png --carriers stego/two.png --out recovered.bin --passphrase-stdin

# 3. Hide a decoy as a second independent volume.
.venv/bin/python cli.py encode --carriers img/one.png --carriers img/two.png --in real.bin --decoy decoy.bin \
  --out-dir ./stego --passphrase-stdin        # reads two passphrases, one per line

# 4. Inspect capacity and steganalysis metrics.
.venv/bin/python cli.py analyze --carriers stego/one.png --carriers stego/two.png --metrics psnr,ssim,chi-square --json

# 5. Simulate 40% droplet loss.
.venv/bin/python cli.py simulate --k 64 --drop 0.40 --seed 7 --json
```

Passphrases are read from a TTY prompt or standard input. They are deliberately not
accepted on argv by default because argv is visible in shell history and process
listings. `--allow-argv-passphrase` exists for automation and prints a warning.

Start the HTTP service with `make run` (uvicorn on 127.0.0.1:8000):

```bash
curl -s http://127.0.0.1:8000/health
curl -s -F "files=@stego/one.png" -F "references=@img/one.png" \
  http://127.0.0.1:8000/api/analyze | jq '.images[0]'
curl -s -X POST http://127.0.0.1:8000/api/simulate \
  -H "content-type: application/json" -d '{"k":64,"drop":0.4,"seed":7}'
```

## Environment variables

| Variable | Default | Read by | Meaning |
| --- | --- | --- | --- |
| `VAULT_BLOCK_SIZE` | `256` | container | Fountain block size in bytes, 16..4096 |
| `VAULT_OVERHEAD` | `1.45` | container | Droplets per source block, 1.05..8.0 |
| `VAULT_FLAT_THRESHOLD` | `20` | container, CLI, API | Percentile of flattest 8x8 blocks to exclude |
| `VAULT_KDF_TIME_COST` | `3` | container, CLI | Argon2id time cost |
| `VAULT_KDF_MEMORY_KIB` | `65536` | container, CLI | Argon2id memory in KiB |
| `VAULT_KDF_PARALLELISM` | `2` | container, CLI | Argon2id lanes |
| `VAULT_MAX_UPLOAD_BYTES` | `8388608` | server | Largest accepted upload |
| `VAULT_LOG_LEVEL` | `INFO` | CLI and API | Python logging level |
| `SFV_HOST` | `127.0.0.1` | Makefile | uvicorn bind address; must be exported, not just written to `.env` |
| `SFV_PORT` | `8000` | Makefile | uvicorn port; must be exported, not just written to `.env` |

Copy `.env.example` to `.env` for local overrides. Lowering the Argon2id parameters
weakens passphrase resistance and is only appropriate for tests.

## HTTP API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | none | service status and version |
| POST | `/api/analyze` | multipart `files`, optional `references` | per-image capacity, LSB entropy, chi-square, PSNR/SSIM |
| POST | `/api/simulate` | JSON `k`, `drop`, `seed`, `overhead` | droplet counters and completion flag |

`/api/analyze` rejects JPEG and animated uploads with 422, enforces the upload limit with
413, and matches references to carriers by position. The response is a typed Pydantic
model, so the JSON shape is stable for clients.

## Security and steganalysis

**Chi-square attacks.** Westfeld's pair-of-values attack compares the observed counts of
byte pairs `(2i, 2i+1)`. A sequential embedder pushes those pairs toward equality and the
chi-square p-value rises toward 1. `vault/metrics.py` reports the pooled statistic with a
Wilson-Hilferty p-value. Texture-adaptive placement helps because flat regions keep their
original histograms; the flip mask keeps the written LSBs balanced instead of leaving a
biased pattern; and the payload is spread over several carriers, so no single image holds
enough sequential data for a confident test. Chi-square is still a weak test in isolation:
it cannot prove a payload exists, and a carefully textured carrier can produce a high
p-value without any payload.

**Crypto.** Argon2id (time 3, 64 MiB, 2 lanes) raises the cost of passphrase guessing.
HKDF-SHA256 separates the derived key from the Argon2id output. ChaCha20-Poly1305
authenticates each volume with the volume identifier as associated data, so a blob from
volume A cannot be replayed into volume B. Duplicate droplet frames are ignored by the
fountain decoder, and the container checks the droplet stream digest and payload digest.

**Deniability threat model.** An adversary who has the carrier set and the manifest can
count eligible slots and observe that about 90% are touched, but cannot tell whether that
is one volume plus padding or two volumes. Pass A authenticates volume A only; B remains
random-looking noise under that key, and the same holds in reverse. The limits matter:

- Two stego sets produced from the same carrier set at different times correlate; repeated
  steganographic use of one image is detectable by pixel comparison.
- The manifest reveals the carrier order and salt. Losing the manifest loses the volumes;
  an adversary holding it gains a decryption oracle if they also guess passphrases.
- Traffic analysis, file timestamps, and the existence of the tool itself are outside the
  cryptographic model.
- Deniability is not coercion resistance. Someone who can compel both passphrases learns
  both volumes.
- Lossy re-encoding, resizing, cropping, or screenshotting a carrier destroys the payload.
  Lossless copies preserve it.

## Performance

Measured on the build host (2 carriers, 512x512 RGB PNG, 32 KiB payload, block size 256,
Argon2id reduced to 8 MiB / time 1 solely for the timing run):

| Operation | Time | Notes |
| --- | --- | --- |
| Encode (2 volumes) | 1.42 s | 1,132,176 eligible bits used (566,088 per volume), PSNR 52.56 dB |
| Decode | 2.03 s | two KDF attempts (B fails, A succeeds) |
| Argon2id default | 0.097 s | 64 MiB, time 3, 2 lanes |
| LT encode, k=512 | 0.191 s | 743 droplets |
| LT decode, k=512 | 0.350 s | peeling plus GF(2) residual |
| SSIM, 512x512 | ~35 ms | 8x8 Gaussian window |
| Capacity, 512x512 pair | 1.26 M bits | 80% of blocks eligible, ~70.8 kB (69.1 KiB) per volume |

Production Argon2id at 64 MiB adds roughly 0.1 s per derive, so a full decode with a wrong
volume attempt is about 2.2 s on this host. WebP carriers are slower to write than PNG but
remain lossless.

## Tests

```bash
python -m pytest -q
```

The suite has 29 tests in four files plus shared fixtures, with zero skips and no network
or Docker dependency:

```
tests/test_fountain.py    12 tests  distribution, round-trip, 40% loss over 10 seeds, the
                                     1.45x twenty-seed guarantee, duplicates, corrupt frames,
                                     progress, determinism
tests/test_stego.py        6 tests  PSNR >= 42 dB, SSIM >= 0.985, flat-block avoidance,
                                     capacity limits, JPEG rejection, wrong passphrase
tests/test_deniability.py  6 tests  dual-volume separation, open order, tampering,
                                     wrong passphrase, disjoint regions, padding parity
tests/test_cli.py          5 tests  encode/decode integration, analyze metrics JSON,
                                     simulate, FastAPI TestClient health/analyze/simulate
```

Useful Make targets: `make install`, `make test`, `make lint`, `make run`. Override the
interpreter with `make test PYTHON=/path/to/python`. `make lint` runs Ruff; there is no
TypeScript project in this stage, so no `tsc` or Vitest step is required. Docker is
optional; `docker-compose.yml` builds the API with a pinned Python 3.12.4 base image and a
healthcheck, but the test suite never calls Docker.

## Repository layout

| Path | Purpose |
| --- | --- |
| `vault/fountain/lt_codes.py` | Robust soliton table, encoder, peeling decoder, GF(2) finish |
| `vault/crypto/kdf.py` | Argon2id + HKDF key derivation, ChaCha20-Poly1305 seal/open |
| `vault/stego/adaptive_lsb.py` | Sobel capacity map, slot permutations, LSB read/write |
| `vault/stego/plausible_deniability.py` | Dual-volume slot planning, sealing, opening |
| `vault/container.py` | Manifest persistence, volume framing, encode/decode/analyze/simulate |
| `vault/metrics.py` | PSNR, SSIM, LSB entropy, chi-square |
| `cli.py` | Typer commands: encode, decode, analyze, simulate |
| `server/app.py` | FastAPI health, analyze, simulate endpoints |
| `tests/` | Deterministic unit and integration tests |
| `pyproject.toml` | Dependencies, pytest/ruff configuration, console script |
| `Makefile` | install, test, lint, run targets |
| `docker-compose.yml` | Optional containerized API with healthcheck |

## License

MIT. See `LICENSE`.
