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
learn_query_file="$(yq e -r '.learn_queries' "$config_file")"
learn_nns_file="$(yq e -r '.learn_neighbor' "$config_file")"
fused_data_file="$(yq e -r '.fused_data' "$config_file")"
K_at_p45="$(yq e -r '.K_at_p45' "$config_file")"
K_at_p60="$(yq e -r '.K_at_p60' "$config_file")"
K_at_p70="$(yq e -r '.K_at_p70' "$config_file")"

require_nonnull "dataset"          "$dataset"          "${config_file}:.name"
require_nonnull "data_file"        "$data_file"        "${config_file}:.data"
require_nonnull "query_file"       "$query_file"       "${config_file}:.queries"
require_nonnull "learn_name"       "$learn_name"       "${config_file}:.learn_name"
require_nonnull "learn_query_file" "$learn_query_file" "${config_file}:.learn_queries"
require_nonnull "learn_nns_file"   "$learn_nns_file"   "${config_file}:.learn_neighbor"
require_nonnull "fused_data"       "$fused_data_file"  "${config_file}:.fused_data"
require_nonnull "K_at_p45"         "$K_at_p45"         "${config_file}:.K_at_p45"
require_nonnull "K_at_p60"         "$K_at_p60"         "${config_file}:.K_at_p60"
require_nonnull "K_at_p70"         "$K_at_p70"         "${config_file}:.K_at_p70"

export MKL_THREADING_LAYER=GNU
export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

L_list="10 20 40 80 160 320 640 1280 2560 5120"
K_list=(1 10 100 "$K_at_p45" "$K_at_p60" "$K_at_p70")

M_sq=100
M_pjbp_list=(4 8 16 32 64 128)
mult_list=(2 4 8)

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

L_search_spec="$(build_spec)"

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
  echo "learn_query_file=${learn_query_file}"
  echo "learn_nns_file=${learn_nns_file}"
  echo "fused_data_file=${fused_data_file}"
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
  echo "L_search_spec=${L_search_spec}"
  echo "M_sq=${M_sq}"
  echo "M_pjbp_list=${M_pjbp_list[*]}"
  echo "mult_list=${mult_list[*]}"
  echo "cdmg_repo=/work/index_execution/algorithm/cdmg"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_cdmg() {
  local M_pjbp="$1"
  local L_pjpq="$2"

  local outdir="../../${result_path}/${dataset}/cdmg/${learn_name}"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${M_pjbp}_${M_sq}_${L_pjpq}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] M_pjbp=${M_pjbp} L_pjpq=${L_pjpq} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  M_pjbp=${M_pjbp} L_pjpq=${L_pjpq} -> ${out_tsv}"
  ./build/main \
    --data "../../data/${dataset}/${data_file}" \
    --fused_data "../../data/${dataset}/${fused_data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --sampled_query "../../data/${dataset}/${learn_query_file}" \
    --learn_base_nn "../../data/${dataset}/${learn_nns_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --M_sq "$M_sq" \
    --M_pjbp "$M_pjbp" \
    --L_pjpq "$L_pjpq" \
    --L_search_spec "$L_search_spec"
}

cd /work/index_execution/algorithm/cdmg

for M_pjbp in "${M_pjbp_list[@]}"; do
  for mult in "${mult_list[@]}"; do
    L_pjpq=$(( M_pjbp * mult ))
    run_cdmg "$M_pjbp" "$L_pjpq"
  done
done

echo "Done. Results under: ${result_root}/${dataset}/cdmg/${learn_name}/"
