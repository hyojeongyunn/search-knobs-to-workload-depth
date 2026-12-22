#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 data.yaml"
  exit 1
fi

data_config="$(realpath "$1")"

if [ ! -f "$data_config" ]; then
  echo "Error: Configuration file '$data_config' does not exist."
  exit 1
fi

if ! command -v yq &> /dev/null; then
  echo "Error: yq is not installed."
  exit 1
fi

require_nonnull() {
  local name="$1"
  local val="$2"
  local where="$3"
  if [ -z "$val" ] || [ "$val" = "null" ]; then
    echo "Error: missing/null '${name}' at ${where}"
    exit 1
  fi
}

dataset="$(yq e -r '.name' "$data_config")"
data_file="$(yq e -r '.data' "$data_config")"
query_file="$(yq e -r '.queries' "$data_config")"
learn_name="$(yq e -r '.learn_name' "$data_config")"
K_at_p90="$(yq e -r '.K_at_p90' "$data_config")"
K_at_p95="$(yq e -r '.K_at_p95' "$data_config")"
K_at_p99="$(yq e -r '.K_at_p99' "$data_config")"

require_nonnull "dataset"    "$dataset"    "${data_config}:.name"
require_nonnull "data_file"  "$data_file"  "${data_config}:.data"
require_nonnull "query_file" "$query_file" "${data_config}:.queries"
require_nonnull "learn_name" "$learn_name" "${data_config}:.learn_name"
require_nonnull "K_at_p90"   "$K_at_p90"   "${data_config}:.K_at_p90"
require_nonnull "K_at_p95"   "$K_at_p95"   "${data_config}:.K_at_p95"
require_nonnull "K_at_p99"   "$K_at_p99"   "${data_config}:.K_at_p99"

direction="$learn_name"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_ENABLE_INSTRUCTIONS=AVX2

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

K_list=(1 10 100 "$K_at_p90" "$K_at_p95" "$K_at_p99")
thread_list="1,4,8,16,32"

build_k_spec() {
  local spec=""
  for K in "${K_list[@]}"; do
    if [ -z "$spec" ]; then spec="${K}"; else spec="${spec};${K}"; fi
  done
  printf '%s' "$spec"
}

mkdir -p "$result_root"
manifest="${result_root}/manifest.log"

{
  echo "timestamp=${timestamp}"
  echo "script=$(realpath "$0" 2>/dev/null || echo "$0")"
  echo "data_config=${data_config}"
  echo "dataset=${dataset}"
  echo "data_file=${data_file}"
  echo "query_file=${query_file}"
  echo "learn_name=${learn_name}"
  echo "direction=${direction}"
  echo "result_root=${result_root}"
  echo "pwd_before_cd=$(pwd)"
  echo "user=$(whoami 2>/dev/null || true)"
  echo "host=$(hostname 2>/dev/null || true)"
  echo "uname=$(uname -a 2>/dev/null || true)"
  echo "yq_version=$(yq --version 2>/dev/null || true)"
  echo "OMP_NUM_THREADS=${OMP_NUM_THREADS}"
  echo "OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS}"
  echo "MKL_NUM_THREADS=${MKL_NUM_THREADS}"
  echo "MKL_ENABLE_INSTRUCTIONS=${MKL_ENABLE_INSTRUCTIONS}"
  echo "K_list=${K_list[*]}"
  echo "thread_list=${thread_list}"
  echo "faiss_repo=/work/index_execution/algorithm_multithread/faiss"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_group_faiss_flat() {
  local k_spec="$(build_k_spec)"

  local outdir="../../${result_path}/${dataset}/faiss_flat/${direction}/multi_k"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/ip_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] ${direction} (faiss_flat) -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  ${direction} (faiss_flat K_spec=${k_spec}) -> ${out_tsv}"
  ./build/flat \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --K_spec "$k_spec" \
    --num_threads "$thread_list"
}

cd /work/index_execution/algorithm_multithread/faiss

echo "[RUN] ${direction} => faiss_flat (exhaustive, metric-independent)"
run_group_faiss_flat

echo "Done. Results under: ${result_root}/${dataset}/faiss_flat/${direction}/multi_k/"
