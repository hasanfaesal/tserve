#!/usr/bin/env bash
# Regenerate tserve.grpc stubs from tserve.proto. grpcio-tools is not a runtime dep.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --no-project --with grpcio-tools python -m grpc_tools.protoc -I src \
  --python_out=src --pyi_out=src --grpc_python_out=src \
  src/tserve/grpc/tserve.proto
