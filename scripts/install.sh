#!/usr/bin/env bash
set -euo pipefail

cargo build --release
ln -sf lattice target/release/lat

echo "Built target/release/lattice and linked target/release/lat -> lattice"
