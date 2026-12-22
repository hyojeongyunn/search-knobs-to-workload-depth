#!/bin/bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 config.yaml"
  exit 1
fi

config_file="$(realpath "$1")"

if [ ! -f "$config_file" ]; then
  echo "Error: Configuration file '$config_file' does not exist."
  exit 1
fi

if ! command -v yq &> /dev/null; then
  echo "Error: yq is not installed."
  exit 1
fi

require_nonnull() {
  local name="$1"; local val="$2"; local where="$3"
  if [ -z "$val" ] || [ "$val" = "null" ]; then
    echo "Error: missing/null '${name}' at ${where}"
    exit 1
  fi
}

dataset="$(yq e -r '.name' "$config_file")"
data_file="$(yq e -r '.data' "$config_file")"
query_file="$(yq e -r '.queries' "$config_file")"
learn_name="$(yq e -r '.learn_name' "$config_file")"
K_at_p45="$(yq e -r '.K_at_p45' "$config_file")"
K_at_p70="$(yq e -r '.K_at_p70' "$config_file")"
K_at_p95="$(yq e -r '.K_at_p95' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "learn_name" "$learn_name" "${config_file}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${config_file}:.K_at_p45"
require_nonnull "K_at_p70"   "$K_at_p70"   "${config_file}:.K_at_p70"
require_nonnull "K_at_p95"   "$K_at_p95"   "${config_file}:.K_at_p95"

direction="$learn_name"

export MKL_THREADING_LAYER=GNU
export MKL_ENABLE_INSTRUCTIONS=AVX2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=${BUILD_THREADS:-32}

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

nlist=4096
L_list="10 20 40 80 160 320 640 1280 2560 5120"
K_list=(1 10 100 "$K_at_p45" "$K_at_p70" "$K_at_p95")

M_list=(4 8 16 32 64 128)
mult_list=(2 4 8)
total_bits_list=(1 3 5 7)

build_spec() {
  local spec=""
  for K in "${K_list[@]}"; do
    local vals=""
    for L in $L_list; do
      if [ "$L" -lt "$K" ]; then
        continue
      fi
      if [ -z "$vals" ]; then vals="$L"; else vals="${vals},${L}"; fi
    done
    if [ -n "$vals" ]; then
      if [ -z "$spec" ]; then spec="${K}:${vals}"; else spec="${spec};${K}:${vals}"; fi
    fi
  done
  printf '%s' "$spec"
}

ef_search_spec="$(build_spec)"

mkdir -p "$result_root"
manifest="${result_root}/manifest.log"

{
  echo "timestamp=${timestamp}"
  echo "script=$(realpath "$0" 2>/dev/null || echo "$0")"
  echo "config_file=${config_file}"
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
  echo "K_list=${K_list[*]}"
  echo "L_list=${L_list}"
  echo "ef_search_spec=${ef_search_spec}"
  echo "nlist=${nlist}"
  echo "M_list=${M_list[*]}"
  echo "mult_list=${mult_list[*]}"
  echo "total_bits_list=${total_bits_list[*]}"
  echo "rabitq_repo=/work/index_execution/algorithm/rabitq"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_hnsw_rabitq() {
  local M="$1"
  local ef_construction="$2"

  local outdir="../../${result_path}/${dataset}/hnsw_rabitq/${direction}"
  mkdir -p "$outdir"
  local out_template="${outdir}/${M}_${ef_construction}_b{bits}_results.tsv"

  local todo_bits=()
  for bits in "${total_bits_list[@]}"; do
    local out_tsv="${outdir}/${M}_${ef_construction}_b${bits}_results.tsv"
    if [ -s "$out_tsv" ]; then
      echo "[SKIP] M=${M} efC=${ef_construction} bits=${bits} -> exists: ${out_tsv}"
    else
      todo_bits+=("$bits")
    fi
  done
  if [ "${#todo_bits[@]}" -eq 0 ]; then
    return
  fi

  echo "[RUN]  M=${M} efC=${ef_construction} total_bits=${todo_bits[*]} -> ${out_template}"
  ./build/hnsw_rabitq \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out_template "$out_template" \
    --dist ip \
    --nlist "$nlist" \
    --m "$M" \
    --ef_construction "$ef_construction" \
    --total_bits "${todo_bits[@]}" \
    --ef_search_spec "$ef_search_spec" \
    --build_threads "${BUILD_THREADS:-32}"
}

cd /work/index_execution/algorithm/rabitq

for M in "${M_list[@]}"; do
  for mult in "${mult_list[@]}"; do
    ef_construction=$(( M * mult ))
    run_hnsw_rabitq "$M" "$ef_construction"
  done
done

echo "Done. Results under: ${result_root}/${dataset}/hnsw_rabitq/${direction}/"
