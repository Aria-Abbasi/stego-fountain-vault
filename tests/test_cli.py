"""End-to-end CLI and HTTP API tests on temporary carriers."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from cli import app
from server.app import app as api_app
from vault.stego.adaptive_lsb import write_carrier

runner = CliRunner()
PASSPHRASE = "correct horse battery"


@pytest.fixture
def cli_carriers(tmp_path, noise_image):
    paths = []
    images = []
    for index in range(2):
        image = noise_image(256, seed=40 + index)
        path = tmp_path / f"carrier-{index}.png"
        write_carrier(image, path)
        paths.append(path)
        images.append(image)
    return paths, images


def run_encode(cli_carriers, tmp_path, payload: bytes, passphrase: str = PASSPHRASE):
    paths, _ = cli_carriers
    source = tmp_path / "secret.bin"
    source.write_bytes(payload)
    return runner.invoke(
        app,
        [
            "encode",
            "--carriers",
            str(paths[0]),
            "--carriers",
            str(paths[1]),
            "--in",
            str(source),
            "--out-dir",
            str(tmp_path / "stego"),
            "--passphrase-stdin",
            "--json",
        ],
        input=f"{passphrase}\n",
    )


def test_encode_decode_roundtrip(cli_carriers, tmp_path) -> None:
    payload = bytes(range(256)) * 12
    result = run_encode(cli_carriers, tmp_path, payload)
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["carriers"] == 2
    destination = tmp_path / "recovered.bin"
    decoded = runner.invoke(
        app,
        [
            "decode",
            "--carriers",
            str(tmp_path / "stego"),
            "--out",
            str(destination),
            "--passphrase-stdin",
            "--json",
        ],
        input=f"{PASSPHRASE}\n",
    )
    assert decoded.exit_code == 0, decoded.output
    assert destination.read_bytes() == payload
    assert json.loads(decoded.output)["volume"] == "A"


def test_decode_with_wrong_passphrase_fails(cli_carriers, tmp_path) -> None:
    result = run_encode(cli_carriers, tmp_path, b"payload under lock" * 64)
    assert result.exit_code == 0, result.output
    decoded = runner.invoke(
        app,
        [
            "decode",
            "--carriers",
            str(tmp_path / "stego"),
            "--out",
            str(tmp_path / "nope.bin"),
            "--passphrase-stdin",
        ],
        input="completely wrong passphrase\n",
    )
    assert decoded.exit_code == 1
    assert "error" in decoded.output.lower()
    assert not (tmp_path / "nope.bin").exists()


def test_analyze_reports_json_metrics(cli_carriers, tmp_path) -> None:
    paths, _ = cli_carriers
    result = run_encode(cli_carriers, tmp_path, b"metric payload" * 128)
    assert result.exit_code == 0, result.output
    stego = tmp_path / "stego" / paths[0].name
    analysed = runner.invoke(
        app,
        [
            "analyze",
            "--carriers",
            str(stego),
            "--reference",
            str(paths[0]),
            "--metrics",
            "psnr,ssim,chi-square",
            "--json",
        ],
    )
    assert analysed.exit_code == 0, analysed.output
    report = json.loads(analysed.output)
    row = report["images"][0]
    assert row["psnr_db"] >= 42.0
    assert row["ssim"] >= 0.985
    assert 0.0 <= row["chi_square"]["p_value"] <= 1.0
    assert report["totals"]["carriers"] == 1


def test_simulate_reports_recovery() -> None:
    result = runner.invoke(
        app, ["simulate", "--k", "64", "--drop", "0.4", "--seed", "7", "--json"]
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["complete"] is True
    assert report["decoded_blocks"] == 64
    assert report["droplets_received"] < report["droplets_sent"]


def test_api_health_analyze_and_simulate(cli_carriers, tmp_path) -> None:
    paths, _ = cli_carriers
    encoded = run_encode(cli_carriers, tmp_path, b"api payload" * 200)
    assert encoded.exit_code == 0, encoded.output
    client = TestClient(api_app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    stego = [
        (tmp_path / "stego" / path.name).read_bytes() for path in paths
    ]
    references = [path.read_bytes() for path in paths]
    files = [
        ("files", ("first.png", stego[0], "image/png")),
        ("files", ("second.png", stego[1], "image/png")),
        ("references", ("ref-first.png", references[0], "image/png")),
        ("references", ("ref-second.png", references[1], "image/png")),
    ]
    response = client.post("/api/analyze", files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["images"]) == 2
    assert body["images"][0]["capacity_bits"] > 0
    assert body["images"][0]["psnr_db"] is not None
    assert body["images"][0]["psnr_db"] >= 42.0
    assert 0.0 <= body["images"][0]["chi_square"]["p_value"] <= 1.0

    from io import BytesIO

    buffer = BytesIO()
    Image.new("RGB", (32, 32), color=(120, 120, 120)).save(buffer, format="JPEG")
    rejected = client.post(
        "/api/analyze", files=[("files", ("bad.jpg", buffer.getvalue(), "image/jpeg"))]
    )
    assert rejected.status_code == 422

    simulation = client.post("/api/simulate", json={"k": 32, "drop": 0.2, "seed": 3})
    assert simulation.status_code == 200, simulation.text
    assert simulation.json()["complete"] is True
