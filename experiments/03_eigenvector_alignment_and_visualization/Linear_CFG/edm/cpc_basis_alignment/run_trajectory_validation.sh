#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

uv run python trajectory_selftest.py
uv run python trajectory_validation.py "$@"
