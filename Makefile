VENV := .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PORT ?= 8000
HOST ?= 127.0.0.1

.PHONY: install test lint run encode analyze

install:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

run:
	$(PYTHON) -m uvicorn server.app:app --host $(or $(SFV_HOST),$(HOST)) --port $(or $(SFV_PORT),$(PORT))

encode:
	$(PYTHON) cli.py encode --carriers $(CARRIERS) --in $(PAYLOAD) --out-dir ./stego --passphrase-stdin

analyze:
	$(PYTHON) cli.py analyze --carriers $(CARRIERS) --metrics psnr,ssim,chi-square --json
