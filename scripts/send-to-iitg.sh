#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(git rev-parse main)" = "$(git rev-parse origin/main)" || { echo "Push main first"; exit 1; }
tmp=$(mktemp -d)
trap 'rm -f "$tmp/main.bundle"; rmdir "$tmp"' EXIT
git bundle create "$tmp/main.bundle" refs/heads/main
scp -J knowhere "$tmp/main.bundle" ayon.borthakur@gpu.iitg.ac.in:VLA/pranav-joint.bundle
