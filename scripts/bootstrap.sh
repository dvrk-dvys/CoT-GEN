#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -e .env ]]; then
    (umask 077; set -o noclobber; cat .env.example > .env)
fi

uv sync --locked "$@"
