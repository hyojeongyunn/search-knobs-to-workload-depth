#!/usr/bin/env bash
set -e
case "$1" in
  coco)        dataset=mscoco;     data_dir=../index_execution/data/coco/clip_laion_vitb_32;       chunks=49; extra="--dataset_dir /path/to/dataset/mscoco" ;;
  visualnews)  dataset=visualnews; data_dir=../index_execution/data/visualnews/clip_laion_vitb_32; chunks=1;  extra="--dataset_dir /path/to/dataset/visualnews --visualnews_image_dir /path/to/dataset/visualnews/images" ;;
  wit)         dataset=wit;        data_dir=../index_execution/data/wit/clip_laion_vitb_32;        chunks=1;  extra="--dataset_dir /path/to/dataset/wit/hf_cache --wit_image_dir /path/to/dataset/wit/images --wit_test_ratio 0.005" ;;
  *) echo "usage: bash script/rerank.sh {coco|visualnews|wit}"; exit 1 ;;
esac
mkdir -p "$data_dir/rerank"
for query_chunk in $(seq 0 $chunks); do
  CUDA_VISIBLE_DEVICES=0 python reranker.py \
    --dataset $dataset $extra \
    --knn_path   "$data_dir/t2i_all_nns.ibin" \
    --label_path "$data_dir/t2i_dev_labels.npy" \
    --output_path "$data_dir/rerank/qwen3_reranker_8b_${query_chunk}.json" \
    --batch_size 64 \
    --num_workers 8 \
    --query_chunk ${query_chunk}
done
