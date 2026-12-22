#!/usr/bin/env bash
set -e
for w in "coco t2i image query/text t2i_labels.npy" \
         "coco i2t text query/image i2t_labels.npy" \
         "visualnews t2i image dev/text t2i_dev_labels.npy" \
         "visualnews i2t text dev/image i2t_dev_labels.npy" \
         "wit t2i image dev/text t2i_dev_labels.npy"; do
  set -- $w
  dir=../index_execution/data/$1/clip_laion_vitb_32
  CUDA_VISIBLE_DEVICES=0 python corpus_growth.py \
    --base_file $dir/data/$3.fbin \
    --query_file $dir/$4.fbin \
    --label_path $dir/$5 \
    --output_path $dir/corpus_growth/$2.json
done

dir=../index_execution/data/coco/clip_laion_vitb_32
CUDA_VISIBLE_DEVICES=0 python corpus_growth.py \
    --base_file $dir/data/image.fbin \
    --query_file $dir/query/text.fbin \
    --label_path $dir/t2i_labels.npy \
    --foreign_file ../index_execution/data/visualnews/clip_laion_vitb_32/data/image.fbin \
    --output_path $dir/corpus_growth/t2i_visualnews.json
