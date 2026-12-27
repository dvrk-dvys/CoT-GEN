#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

uv lock --check
uv run --no-sync ruff check src/cot_gen tests scripts
uv run --no-sync ruff format --check src/cot_gen tests scripts
uv run --no-sync python -m pytest -q
