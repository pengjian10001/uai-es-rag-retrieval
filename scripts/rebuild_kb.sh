#!/usr/bin/env bash
set -euo pipefail

python -m src.cli ingest --input data/raw --rebuild
