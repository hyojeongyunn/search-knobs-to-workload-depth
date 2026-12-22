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
dim="$(yq e -r '.dim' "$config_file")"
K_at_p90="$(yq e -r '.K_at_p90' "$config_file")"
K_at_p95="$(yq e -r '.K_at_p95' "$config_file")"
K_at_p99="$(yq e -r '.K_at_p99' "$config_file")"

require_nonnull "dataset"    "$dataset"    "${config_file}:.name"
require_nonnull "data_file"  "$data_file"  "${config_file}:.data"
require_nonnull "query_file" "$query_file" "${config_file}:.queries"
require_nonnull "dim"        "$dim"        "${config_file}:.dim"
require_nonnull "K_at_p90"   "$K_at_p90"   "${config_file}:.K_at_p90"
require_nonnull "K_at_p95"   "$K_at_p95"   "${config_file}:.K_at_p95"
require_nonnull "K_at_p99"   "$K_at_p99"   "${config_file}:.K_at_p99"

half_dim=$(( dim / 2 ))

export MKL_ENABLE_INSTRUCTIONS=AVX2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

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

ivfpqfs_m="$half_dim"
ivfpqfs_nbits=4
ivfpqfs_bbs=32

timestamp="$(date +'%Y-%m-%d-%H-%M')"
result_path="results/${timestamp}"
result_root="/work/index_execution/${result_path}"

K_list=(1 10 100 "$K_at_p90" "$K_at_p95" "$K_at_p99")
nlist_grid=(16 64 256 512 1024 2048 4096)

build_cluster_spec() {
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
  echo "dim=${dim}"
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
  echo "ivfpqfs_m=${ivfpqfs_m}"
  echo "ivfpqfs_nbits=${ivfpqfs_nbits}"
  echo "ivfpqfs_bbs=${ivfpqfs_bbs}"
  echo "faiss_repo=/work/index_execution/algorithm/faiss"
} > "$manifest"
echo "Wrote manifest: $manifest"

run_faiss_ivf() {
  local nlist="$1"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes list is not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_cluster_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/faiss_ivf"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${nlist}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] faiss_ivf nlist=${nlist} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  faiss_ivf nlist=${nlist} -> ${out_tsv}"
  ./build/ivf \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --nprobe_spec "$nprobe_spec"
}

run_faiss_ivfpqfs() {
  local nlist="$1"

  local np_list="${nprobes[$nlist]:-}"
  if [ -z "${np_list}" ]; then
    echo "Error: nprobes list is not defined for nlist=${nlist}"
    exit 1
  fi
  local nprobe_spec="$(build_cluster_spec "$np_list")"

  local outdir="../../${result_path}/${dataset}/faiss_ivfpqfs"
  mkdir -p "$outdir"

  local out_tsv="${outdir}/${nlist}_${ivfpqfs_m}_${ivfpqfs_nbits}_${ivfpqfs_bbs}_results.tsv"
  if [ -s "$out_tsv" ]; then
    echo "[SKIP] faiss_ivfpqfs nlist=${nlist} -> exists: ${out_tsv}"
    return
  fi

  echo "[RUN]  faiss_ivfpqfs nlist=${nlist} m=${ivfpqfs_m} nbits=${ivfpqfs_nbits} bbs=${ivfpqfs_bbs} -> ${out_tsv}"
  ./build/ivfpqfs \
    --data "../../data/${dataset}/${data_file}" \
    --query "../../data/${dataset}/${query_file}" \
    --tsv_out "$out_tsv" \
    --dist ip \
    --nlist "$nlist" \
    --m "$ivfpqfs_m" \
    --nbits "$ivfpqfs_nbits" \
    --bbs "$ivfpqfs_bbs" \
    --nprobe_spec "$nprobe_spec"
}

cd /work/index_execution/algorithm/faiss

for nlist in "${nlist_grid[@]}"; do
  run_faiss_ivf "$nlist"
  run_faiss_ivfpqfs "$nlist"
done

echo "Done. Results under: ${result_root}/${dataset}/faiss_*/"
