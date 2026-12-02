#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python3}"
if [[ $# -eq 0 ]]; then
    exec "$PYTHON_BIN" -u claims/pinn_gan_table2/src/audit_pinn_gan.py --mode self_check
fi
exec "$PYTHON_BIN" -u claims/pinn_gan_table2/src/audit_pinn_gan.py "$@"
