#!/usr/bin/env bash
set -euo pipefail

ES_HOME="/Users/pengjian/tools/elasticsearch-8.15.3"

if [ ! -d "$ES_HOME" ]; then
  echo "ES directory not found: $ES_HOME"
  exit 1
fi

cd "$ES_HOME"
./bin/elasticsearch
