#!/usr/bin/env bash
set -eu
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$APP_DIR/.venv/bin/python" "$APP_DIR/scanner.py" "$@"
