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
K_at_p90="$(yq e -r '.K_at_p90' "$config_file")"
K_at_p95="$(yq e -r '.K_at_p95' "$config_file")"
K_at_p99="$(yq e -r '.K_at_p99' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "learn_name" "$learn_name" "${config_file}:.learn_name"
require_nonnull "K_at_p90"   "$K_at_p90"   "${config_file}:.K_at_p90"
require_nonnull "K_at_p95"   "$K_at_p95"   "${config_file}:.K_at_p95"
require_nonnull "K_at_p99"   "$K_at_p99"   "${config_file}:.K_at_p99"

direction="$learn_name"

export MKL_THREADING_LAYER=GNU
export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

L_list="10 20 40 80 160 320 640 1280 2560 5120"
K_list=(1 10 100 "$K_at_p90" "$K_at_p95" "$K_at_p99")

max_degree_list=(8 16 32 64)
mult_list=(2 4 8)
alpha_list=(1.0 1.2 1.4 1.6 1.8 2.0)

AMPLIFICATION_FACTOR=100

build_spec() {
  local spec=""
  for K in "${K_list[@]}"; do
    local cap=$(( AMPLIFICATION_FACTOR * K ))
    if [ "$cap" -lt 1000 ]; then cap=1000; fi

    local vals=""
    for L in $L_list; do
      if [ "$L" -lt "$K" ] || [ "$L" -gt "$cap" ]; then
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
  echo "MKL_ENABLE_INSTRUCTIONS=${MKL_ENABLE_INSTRUCTIONS}"
  echo "K_list=${K_list[*]}"
  echo "L_list=${L_list}"
  echo "ef_search_spec=${ef_search_spec}"
  echo "max_degree_list=${max_degree_list[*]}"
  echo "mult_list=${mult_list[*]}"
  echo "alpha_list=${alpha_list[*]}"
  echo "amplification_factor=${AMPLIFICATION_FACTOR}"
  echo "vsag_repo=/work/index_execution/algorithm/vsag"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_vsag() {
  local max_degree="$1"
  local ef_construction="$2"
  local alpha="$3"

  local outdir="../../${result_path}/${dataset}/vsag/${direction}"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${max_degree}_${ef_construction}_${alpha}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] max_degree=${max_degree} ef_construction=${ef_construction} alpha=${alpha} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  max_degree=${max_degree} ef_construction=${ef_construction} alpha=${alpha} -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --max_degree "$max_degree" \
    --ef_construction "$ef_construction" \
    --alpha "$alpha" \
    --ef_search_spec "$ef_search_spec"
}

cd /work/index_execution/algorithm/vsag

for max_degree in "${max_degree_list[@]}"; do
  for mult in "${mult_list[@]}"; do
    ef_construction=$(( max_degree * mult ))
    for alpha in "${alpha_list[@]}"; do
      run_vsag "$max_degree" "$ef_construction" "$alpha"
    done
  done
done

echo "Done. Results under: ${result_root}/${dataset}/vsag/${direction}/"
