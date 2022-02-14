"""Command line interface for Stego Fountain Vault."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import typer

from vault import container
from vault.container import ContainerError
from vault.crypto.kdf import AuthenticationError, KDFError
from vault.fountain.lt_codes import FountainError, IntegrityError
from vault.stego.adaptive_lsb import CapacityError, CarrierFormatError, StegoError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Hide encrypted fountain-coded volumes inside lossless PNG/WebP carriers.",
)
LOG = logging.getLogger("vault.cli")


def _configure_logging() -> None:
    # Loading the dotenv file first is what makes VAULT_LOG_LEVEL in .env effective.
    container.load_env_file()
    level = os.environ.get("VAULT_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, level, logging.WARNING), format="%(levelname)s %(name)s: %(message)s")


def _fail(exc: Exception) -> None:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(code=1)


def _passphrase(
    value: str | None,
    allow_argv: bool,
    stdin_flag: bool,
    prompt_text: str,
) -> str:
    if value is not None:
        if not allow_argv:
            typer.echo(
                "error: argv passphrases are disabled; use --passphrase-stdin or a TTY prompt",
                err=True,
            )
            raise typer.Exit(code=2)
        typer.echo(
            "warning: --passphrase is visible in shell history and process listings",
            err=True,
        )
        return value
    if stdin_flag or not sys.stdin.isatty():
        line = sys.stdin.readline()
        if not line:
            typer.echo("error: expected a passphrase on standard input", err=True)
            raise typer.Exit(code=2)
        return line.rstrip("\r\n")
    return typer.prompt(prompt_text, hide_input=True)


def _validate_metrics(raw: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    unknown = [name for name in names if name not in container.METRIC_NAMES]
    if unknown:
        typer.echo(f"error: unknown metric: {unknown[0]}", err=True)
        raise typer.Exit(code=2)
    if not names:
        typer.echo("error: at least one metric is required", err=True)
        raise typer.Exit(code=2)
    return names


@app.command()
def encode(
    carriers: list[Path] = typer.Option(..., "--carriers", "-c", exists=True, dir_okay=False, readable=True),
    input_file: Path = typer.Option(..., "--in", "-i", exists=True, dir_okay=False, readable=True),
    out_dir: Path = typer.Option(Path("./stego"), "--out-dir", "-o"),
    decoy: Path | None = typer.Option(None, "--decoy", exists=True, dir_okay=False, readable=True),
    passphrase: str | None = typer.Option(None, "--passphrase", help="Use only with --allow-argv-passphrase."),
    decoy_passphrase: str | None = typer.Option(None, "--decoy-passphrase", hidden=True),
    passphrase_stdin: bool = typer.Option(False, "--passphrase-stdin"),
    allow_argv_passphrase: bool = typer.Option(False, "--allow-argv-passphrase"),
    block_size: int | None = typer.Option(None, "--block-size", min=16, max=4096),
    overhead: float | None = typer.Option(None, "--overhead", min=1.05, max=8.0),
    flat_threshold: float | None = typer.Option(None, "--flat-threshold", min=0.0, max=99.0),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Embed one payload, or a payload plus a decoy, into a carrier set."""

    _configure_logging()
    try:
        payload = input_file.read_bytes()
        secret = _passphrase(passphrase, allow_argv_passphrase, passphrase_stdin, "Passphrase")
        decoy_bytes = decoy.read_bytes() if decoy is not None else None
        decoy_secret = None
        if decoy is not None:
            decoy_secret = _passphrase(
                decoy_passphrase, allow_argv_passphrase, passphrase_stdin, "Decoy passphrase"
            )
        result = container.encode(
            payload,
            secret,
            carriers,
            out_dir,
            decoy=decoy_bytes,
            decoy_passphrase=decoy_secret,
            block_size=block_size,
            overhead=overhead,
            flat_threshold=flat_threshold,
        )
    except (ContainerError, CapacityError, CarrierFormatError, KDFError, ValueError, OSError) as exc:
        _fail(exc)
        return
    summary = {
        "out_dir": str(result.out_dir),
        "carriers": len(result.manifest.carriers),
        "bits_used": sum(record.bits_used for record in result.manifest.carriers),
        "psnr_db": [round(value, 3) for value in result.psnr_db],
        "ssim": [round(value, 6) for value in result.ssim],
        # Report the manifest total, not the sum of the real headers: a single-volume pack writes a
        # padded total that matches a dual pack, and the real header sum would give it away.
        "droplets": sum(record.droplets_embedded for record in result.manifest.carriers),
    }
    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        typer.echo(f"wrote {summary['carriers']} stego carrier(s) to {result.out_dir}")
        typer.echo(f"bits used: {summary['bits_used']}  droplets: {summary['droplets']}")
        typer.echo("psnr: " + ", ".join(f"{value:.2f} dB" for value in result.psnr_db))


@app.command()
def decode(
    carriers: list[Path] = typer.Option(..., "--carriers", "-c", exists=True, readable=True),
    out: Path = typer.Option(..., "--out", "-o"),
    passphrase: str | None = typer.Option(None, "--passphrase"),
    passphrase_stdin: bool = typer.Option(False, "--passphrase-stdin"),
    allow_argv_passphrase: bool = typer.Option(False, "--allow-argv-passphrase"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Recover the payload from a stego carrier set."""

    _configure_logging()
    try:
        secret = _passphrase(passphrase, allow_argv_passphrase, passphrase_stdin, "Passphrase")
        result = container.decode(carriers, secret)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(result.payload)
    except AuthenticationError as exc:
        _fail(exc)
        return
    except (ContainerError, FountainError, IntegrityError, CapacityError, StegoError, KDFError, OSError) as exc:
        _fail(exc)
        return
    summary = {
        "out": str(out),
        "bytes": len(result.payload),
        "volume": result.volume_id,
        "sha256": hashlib.sha256(result.payload).hexdigest(),
    }
    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        typer.echo(f"recovered {summary['bytes']} bytes from volume {result.volume_id} into {out}")


@app.command()
def analyze(
    carriers: list[Path] = typer.Option(..., "--carriers", "-c", exists=True, dir_okay=False, readable=True),
    metrics: str = typer.Option("psnr,ssim,chi-square", "--metrics"),
    reference: list[Path] | None = typer.Option(None, "--reference", exists=True, dir_okay=False),
    flat_threshold: float | None = typer.Option(None, "--flat-threshold", min=0.0, max=99.0),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Report capacity, chi-square, and optional PSNR/SSIM metrics."""

    if flat_threshold is None:
        flat_threshold = container.Settings.from_env().flat_threshold

    _configure_logging()
    requested = _validate_metrics(metrics)
    try:
        report = container.analyse(
            carriers,
            metrics=requested,
            reference_paths=reference,
            flat_threshold=flat_threshold,
        )
    except (CarrierFormatError, StegoError, OSError, ValueError) as exc:
        _fail(exc)
        return
    if json_output:
        typer.echo(json.dumps(report, indent=2))
        return
    for row in report["images"]:
        typer.echo(f"{row['name']}  {row['width']}x{row['height']}  capacity={row['capacity_bits']} bits")
        if "chi_square" in row:
            typer.echo(f"  chi-square p={row['chi_square']['p_value']:.4f}")
        if "psnr_db" in row and row["psnr_db"] is not None:
            typer.echo(f"  psnr={row['psnr_db']:.2f} dB")
        if "ssim" in row and row["ssim"] is not None:
            typer.echo(f"  ssim={row['ssim']:.6f}")
        if row.get("unavailable"):
            missing = ", ".join(row["unavailable"]["metrics"])
            typer.echo(f"  {missing} unavailable: {row['unavailable']['reason']}")


@app.command()
def simulate(
    k: int = typer.Option(64, "--k", min=1, max=5000),
    drop: float = typer.Option(0.40, "--drop", min=0.0, max=0.999),
    seed: int = typer.Option(7, "--seed", min=0),
    overhead: float = typer.Option(1.45, "--overhead", min=1.05, max=8.0),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate droplet loss and report peeled recovery counters."""

    _configure_logging()
    try:
        report = container.simulate(k=k, drop=drop, seed=seed, overhead=overhead)
    except ValueError as exc:
        _fail(exc)
        return
    if json_output:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(
            f"k={report['k']} sent={report['droplets_sent']} received={report['droplets_received']} "
            f"decoded={report['decoded_blocks']} complete={report['complete']}"
        )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
