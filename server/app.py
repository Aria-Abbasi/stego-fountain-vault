"""JSON HTTP endpoints for stego analysis and recovery simulation."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from vault import container
from vault.stego.adaptive_lsb import CarrierFormatError, StegoError, image_from_bytes

LOG = logging.getLogger("vault.server")


def _configure_logging() -> None:
    """Read .env first, then apply VAULT_LOG_LEVEL to the service as the docs promise."""
    import os

    container.load_env_file()
    level = os.environ.get("VAULT_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )


_configure_logging()
app = FastAPI(title="Stego Fountain Vault", version="1.0.0")


class ChiSquareResult(BaseModel):
    statistic: float
    degrees_of_freedom: int
    p_value: float


class ImageAnalysis(BaseModel):
    name: str
    width: int
    height: int
    capacity_bits: int
    eligible_ratio: float
    lsb_entropy: float
    chi_square: ChiSquareResult | None = None
    psnr_db: float | None = None
    ssim: float | None = None
    unavailable: dict[str, object] | None = None


class AnalyzeTotals(BaseModel):
    carriers: int
    capacity_bits: int
    mean_lsb_entropy: float


class AnalyzeResponse(BaseModel):
    images: list[ImageAnalysis]
    totals: AnalyzeTotals
    metrics: list[str]


class SimulationRequest(BaseModel):
    k: int = Field(default=64, ge=1, le=5000)
    drop: float = Field(default=0.40, ge=0.0, lt=1.0)
    seed: int = Field(default=7, ge=0)
    overhead: float = Field(default=1.45, ge=1.05, le=8.0)


class SimulationResponse(BaseModel):
    seed: int
    k: int
    block_size: int
    droplets_sent: int
    droplets_received: int
    droplets_dropped: int
    decoded_blocks: int
    progress: float
    dud: int
    complete: bool


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "service": "stego-fountain-vault", "version": 1}


def _read_upload(upload: UploadFile, limit: int) -> tuple[str, bytes]:
    name = Path(upload.filename or "carrier.png").name or "carrier.png"
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="upload exceeds VAULT_MAX_UPLOAD_BYTES")
    return name, data


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(
    files: list[UploadFile] = File(...),
    references: list[UploadFile] | None = File(None),
) -> AnalyzeResponse:
    if not files:
        raise HTTPException(status_code=422, detail="at least one carrier is required")
    if references is not None and len(references) != len(files):
        raise HTTPException(status_code=422, detail="reference count must match carrier count")
    settings = container.Settings.from_env()
    names: list[str] = []
    carriers = []
    try:
        for index, upload in enumerate(files):
            name, data = _read_upload(upload, settings.max_upload_bytes)
            if name in names:
                name = f"{index}-{name}"
            names.append(name)
            carriers.append(image_from_bytes(data))
        reference_images = None
        if references:
            reference_images = []
            for upload in references:
                _, data = _read_upload(upload, settings.max_upload_bytes)
                reference_images.append(image_from_bytes(data))
        report = container.analyse_images(
            carriers,
            names,
            metrics=container.METRIC_NAMES,
            references=reference_images,
            flat_threshold=settings.flat_threshold,
        )
    except CarrierFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StegoError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        # A reference that does not match the carrier geometry is a caller error, not a 500.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    LOG.info("analyzed %d carrier(s) with %d reference(s)", len(carriers), len(references or []))
    return AnalyzeResponse(**report)


@app.post("/api/simulate", response_model=SimulationResponse)
def simulate(request: SimulationRequest) -> SimulationResponse:
    try:
        report = container.simulate(
            k=request.k,
            drop=request.drop,
            seed=request.seed,
            overhead=request.overhead,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    LOG.info("simulated k=%d drop=%.3f seed=%d", request.k, request.drop, request.seed)
    return SimulationResponse(**report)
