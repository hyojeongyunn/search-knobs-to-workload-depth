#!/usr/bin/env bash
set -e
case "$1" in
  coco)        dataset=mscoco;     extra="--dataset_dir /path/to/dataset/mscoco" ;;
  visualnews)  dataset=visualnews; extra="--dataset_dir /path/to/dataset/visualnews --image_dir /path/to/dataset/visualnews/images" ;;
  wit)         dataset=wit;        extra="--dataset_dir /path/to/dataset/wit/hf_cache --image_dir /path/to/dataset/wit/images" ;;
  *) echo "usage: bash script/prepare.sh {coco|visualnews|wit}"; exit 1 ;;
esac
data_dir=../index_execution/data/$1/clip_laion_vitb_32
python prepare.py --dataset $dataset $extra \
    --knn_path "$data_dir/t2i_all_nns.ibin" \
    --label_path "$data_dir/t2i_dev_labels.npy" \
    --out_dir "$data_dir/rerank_latency"
