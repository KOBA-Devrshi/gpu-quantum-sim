# gpu-quantum-sim: install, test, run both experiments, regenerate every plot and the README.
PYTHON ?= python
# Extra flags for the GHZ benchmark, e.g.  make ghz GHZ_ARGS="--max-qubits 28 --max-cpu-qubits 24"
GHZ_ARGS ?=
VQE_ARGS ?=

.PHONY: all install test ghz vqe run quick readme clean help

help:
	@echo "make install | test | ghz | vqe | run | quick | readme | all | clean"

all: install test run

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

ghz:
	$(PYTHON) -m src.ghz_benchmark $(GHZ_ARGS)

vqe:
	$(PYTHON) -m src.h2_vqe $(VQE_ARGS)

# Full experiments + plots + README (GPU part is skipped automatically without an NVIDIA GPU).
run: ghz vqe readme

# Reduced run (< 2 min on CPU); outputs go to results/quick/ and do not touch the full results.
quick:
	$(PYTHON) -m src.ghz_benchmark --quick
	$(PYTHON) -m src.h2_vqe --quick

readme:
	$(PYTHON) -m src.build_readme

clean:
	rm -rf results/quick .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
