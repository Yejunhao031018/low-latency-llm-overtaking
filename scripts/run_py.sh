#!/usr/bin/env bash
set -euo pipefail
# ROOT = project root (parent of scripts/)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env_carla.sh"
exec /home/yjh/carla-venv/bin/python "$@"
