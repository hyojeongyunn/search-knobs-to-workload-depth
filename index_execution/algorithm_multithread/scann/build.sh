#!/bin/bash
# Usage: bash build.sh [--no-lto]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="${here}/include"
outdir="${here}/build"

lto="--features=thin_lto"
for arg in "$@"; do
  case "$arg" in
    --no-lto) lto="" ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

: "${CC:=clang-19}"
export CC

cd "$workspace"
echo "[build] workspace=${workspace} CC=${CC} bazel=$(bazel --version 2>/dev/null || echo '?')"

# shellcheck disable=SC2086
bazel build -c opt ${lto} \
  --copt=-mavx --copt=-mfma \
  --cxxopt=-std=c++17 \
  --copt=-fsized-deallocation \
  --copt=-w \
  //bench:main

mkdir -p "$outdir"
cp -f "bazel-bin/bench/main" "${outdir}/main"
chmod +x "${outdir}/main"
echo "[build] -> ${outdir}/main"
"${outdir}/main" 2>&1 | head -3 || true
