#!/usr/bin/env bash
# Restore the exact cross-time play inputs from the two Git-tracked parts.
set -euo pipefail
cd "$(dirname "$0")/../game/runs_core/stability"
if [[ -f xt_raw.npz ]]; then
    shasum -a 256 -c xt_raw.npz.sha256
    exit
fi
temporary=$(mktemp ./xt_raw.npz.XXXXXXXX)
cat xt_raw.npz.part-aa xt_raw.npz.part-ab > "$temporary"
actual=$(shasum -a 256 "$temporary")
read -r expected _ < xt_raw.npz.sha256
if [[ ${actual%% *} != "$expected" ]]; then
    echo "Cross-time play archive checksum failed" >&2
    exit 1
fi
mv -n "$temporary" xt_raw.npz
shasum -a 256 -c xt_raw.npz.sha256
