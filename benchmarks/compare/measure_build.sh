#!/usr/bin/env bash
# Layer 2: cold release build time, binary size and dependency count per framework.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLCHAIN="1.97.0-x86_64-pc-windows-gnu"
for fw in lc rig swiftide; do
  dir="$ROOT/frameworks/$fw"
  target="/d/rt-bench-cold-$fw"
  rm -rf "$target"
  start=$(date +%s)
  (cd "$dir" && RUSTUP_TOOLCHAIN="$TOOLCHAIN" CARGO_TARGET_DIR="$target" \
    cargo build --release >/dev/null 2>&1)
  end=$(date +%s)
  bin="$target/release/bench-$fw.exe"
  size=$(stat -c%s "$bin" 2>/dev/null || echo 0)
  deps=$(cd "$dir" && RUSTUP_TOOLCHAIN="$TOOLCHAIN" cargo tree -e normal --prefix none 2>/dev/null | sort -u | wc -l)
  printf '%s cold_build=%ss binary=%s_deps=%s\n' "$fw" "$((end-start))" "$size" "$deps"
  rm -rf "$target"
done
