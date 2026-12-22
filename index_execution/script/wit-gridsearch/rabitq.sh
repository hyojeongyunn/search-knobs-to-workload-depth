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
K_at_p60="$(yq e -r '.K_at_p60' "$config_file")"
K_at_p70="$(yq e -r '.K_at_p70' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "learn_name" "$learn_name" "${config_file}:.learn_name"
require_nonnull "K_at_p45"   "$K_at_p45"   "${config_file}:.K_at_p45"
require_nonnull "K_at_p60"   "$K_at_p60"   "${config_file}:.K_at_p60"
require_nonnull "K_at_p70"   "$K_at_p70"   "${config_file}:.K_at_p70"

direction="$learn_name"

export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

nlist_grid=(16 64 256 512 1024 2048 4096)
total_bits_list=(1 3 5 7)

declare -A nprobes
nprobes=(
  ["16"]="1 2 4 8 16"
  ["64"]="1 2 4 8 16 32 64"
  ["256"]="1 2 4 8 16 32 64 128 256"
  ["512"]="1 2 4 8 16 32 64 128 256 512"
  ["1024"]="1 2 4 8 16 32 64 128 256 512 1024"
  ["2048"]="1 2 4 8 16 32 64 128 256 512 1024 2048"
  ["4096"]="1 2 4 8 16 32 64 128 256 512 1024 2048 4096"
)

K_list=(1 10 100 "$K_at_p45" "$K_at_p60" "$K_at_p70")

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

build_nprobe_spec() {
  local vals="$1"
  local vals_csv="${vals// /,}"
  local spec=""
  for K in "${K_list[@]}"; do
    if [ -z "$spec" ]; then spec="${K}:${vals_csv}"; else spec="${spec};${K}:${vals_csv}"; fi
  done
  printf '%s' "$spec"
}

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
  echo "nlist_grid=${nlist_grid[*]}"
  echo "total_bits_list=${total_bits_list[*]}"
  echo "rabitq_repo=/work/index_execution/algorithm/rabitq"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_rabitq() {
  local nlist="$1"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_nprobe_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/rabitq/${direction}"
  mkdir -p "$outdir"
  local out_template="${outdir}/${nlist}_b{bits}_results.tsv"

  local todo_bits=()
  for bits in "${total_bits_list[@]}"; do
    local out_tsv="${outdir}/${nlist}_b${bits}_results.tsv"
    if [ -s "$out_tsv" ]; then
      echo "[SKIP] nlist=${nlist} bits=${bits} -> exists: ${out_tsv}"
    else
      todo_bits+=("$bits")
    fi
  done
  if [ "${#todo_bits[@]}" -eq 0 ]; then
    return
  fi

  echo "[RUN]  nlist=${nlist} total_bits=${todo_bits[*]} -> ${out_template}"
  ./build/rabitq \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out_template "$out_template" \
    --dist ip \
    --nlist "$nlist" \
    --total_bits "${todo_bits[@]}" \
    --nprobe_spec "$nprobe_spec"
}

cd /work/index_execution/algorithm/rabitq

for nlist in "${nlist_grid[@]}"; do
  run_rabitq "$nlist"
done

echo "Done. Results under: ${result_root}/${dataset}/rabitq/${direction}/"
