# From Search Knobs to Workload Depth: Workload-Calibrated ANNS Evaluation for Cross-Modal Retrieval

[![arXiv](https://img.shields.io/badge/arXiv-2612.30078-b31b1b.svg)](https://arxiv.org/abs/2612.30078)

## Embedding Generation

This section describes how to generate embeddings for cross-modal retrieval on MSCOCO, VisualNews, WIT, and MultiVENT 2.0.

### Installation

```bash
pip install torch==2.8.0 torchvision==0.23.0 transformers==5.17.0 open_clip_torch==3.3.0 \
    qwen-vl-utils==0.0.14 decord==0.6.0 pillow numpy tqdm pyarrow
```

`maxsim.py` uses Triton, which comes with PyTorch (triton 3.4.0 for torch 2.8.0).

### Usage

```bash
cd embedding_generation
python encoders.py \
    --dataset mscoco \
    --dataset_dir /path/to/mscoco \
    --model clip_laion_vitb_32 \
    --output_dir ../index_execution/data/coco/clip_laion_vitb_32
```

| `--model` | Embedding |
|---|---|
| `clip_laion_vitb_32`, `clip_laion_vitl_14`, `clip_laion_vitG_14`, `siglip2_vitb_32`, `siglip2_vitl_16` | single vector (OpenCLIP) |
| `qwen3_vl_embedding_2b` | single vector, Qwen3-VL-Embedding-2B; also embeds videos |
| `colpali_v1.3`, `ops_colqwen3_4b` | multi-vector (late interaction), 128-d per token |

### Output Structure

```
output_dir/
├── data/
│   ├── image.fbin      # video.fbin for multivent
│   └── text.fbin       # not for MultiVENT (or multi-vector WIT)
├── query/
│   ├── image.fbin      # not for MultiVENT (or multi-vector WIT)
│   └── text.fbin
├── t2i_labels.npy      # t2v_labels.npy for multivent
├── i2t_labels.npy
└── dim<d>/             # with --mrl_dims
```

Multi-vector models write `<name>_mv.f16` and `<name>_mv_offsets.npy` in place of each `<name>.fbin`.

### File Formats

- `.fbin`: header `[rows: int32, cols: int32]` followed by `float32` data
- `.ibin`: header `[rows: int32, K: int32]` followed by `uint32` neighbor ids, best first
- `_mv.f16`: all token vectors as `float16` `[total_vectors, 128]`; item `i` is rows `offsets[i]:offsets[i+1]` of `_mv_offsets.npy`
- `.npy` labels use `-1` for padding

### Exact Neighbors

Single-vector embeddings use DiskANN's `compute_groundtruth` (built with the indexes below):

```bash
../index_execution/algorithm/diskann/build/compute_groundtruth --data_type float --dist_fn mips \
    --base_file $OUT/data/image.fbin --query_file $OUT/query/text.fbin --gt_file $OUT/t2i_all_nns.ibin --K 50000
```

Multi-vector embeddings use exact MaxSim on all visible GPUs:

```bash
python maxsim.py --emb_dir $OUT --direction t2i --K 50000
python maxsim.py --emb_dir $OUT --direction i2t --K 50000
```

### Adding New Models/Datasets

1. **New model**: Add encoder class in `encoders.py` and update `get_encoder()`
2. **New dataset**: Add loader function in `data_loaders.py` and update main logic

## Coverage Depth and Reranking

Coverage depth and reranking read the exact top-K ground truth of the query set (`t2i_all_nns.ibin`, ids-only `.ibin`) and the labels (`t2i_dev_labels.npy`) from the pre-generated data linked in [Data](#data).

### Coverage Depth

```bash
cd embedding_generation
python build_recall_cache.py \
    --ids_ibin ../index_execution/data/coco/clip_laion_vitb_32/t2i_all_nns.ibin \
    --label_npy ../index_execution/data/coco/clip_laion_vitb_32/t2i_dev_labels.npy \
    --out_npz recall_t2i.npz
```

### Reranking

```bash
bash script/rerank.sh coco    # coco | visualnews | wit
```

### Corpus Growth

```bash
bash script/corpus_growth.sh
```

## Reranking Latency

```bash
cd rerank_latency
pip install aiohttp
bash script/prepare.sh coco    # coco | visualnews | wit
D=../index_execution/data/coco/clip_laion_vitb_32/rerank_latency
bash serve.sh $D               # vLLM 0.30 (Docker), one server per GPU
python measure.py --manifest_dir $D \
    --urls http://localhost:8000,http://localhost:8001,http://localhost:8002,http://localhost:8003
```

## Index Execution

This section describes how to build and run the evaluated ANNS indexes.

### Code Layout

- `algorithm/`: index code for the single-threaded experiments.
- `algorithm_multithread/`: the same indexes with multi-threaded search.
- `algorithm_dist/`: HNSW, RaBitQ (HNSW variant), SymphonyQG, and LoRANN with distance-computation counting, kept separate because the counting can affect QPS.
- `script/<dataset>-{gridsearch, finegrained, multithread, distance}/`: run scripts. `multithread` uses `algorithm_multithread/`, `distance` uses `algorithm_dist/`, and the others use `algorithm/`.

### Docker and Environment

1. Docker build and run
```bash
docker-compose run -d --name experiment dev bash
docker exec -it experiment bash
```

2. Upgrade CMake
```bash
apt-get update
apt-get install -y ca-certificates gnupg wget lsb-release

wget -O - https://apt.kitware.com/keys/kitware-archive-latest.asc | gpg --dearmor > /usr/share/keyrings/kitware-archive-keyring.gpg
. /etc/os-release
echo "deb [signed-by=/usr/share/keyrings/kitware-archive-keyring.gpg] https://apt.kitware.com/ubuntu ${VERSION_CODENAME} main" > /etc/apt/sources.list.d/kitware.list

apt-get update
apt-get install -y --no-install-recommends cmake
cmake --version   # Check 3.24+
```

3. Install essential packages

```bash
pip install scann

wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O /usr/local/bin/yq
chmod +x /usr/local/bin/yq
yq --version
```

### Index Build

The commands below build `algorithm/`. Build `algorithm_multithread/` and `algorithm_dist/` the same way, replacing the folder name. The multi-threaded ScaNN is built with Bazel in a separate container (see `docker/bazel/README.md`).

#### RoarGraph, CDMG
```
cd /work/index_execution/algorithm/<roargraph|cdmg>
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && make -j
```

#### DiskANN, HNSW, OOD_DiskANN, SymphonyQG, LoRANN
```
cd /work/index_execution/algorithm/<diskann|hnsw|ood_diskann|symphonyqg|lorann>
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j
```

#### VSAG

```
cd /work/index_execution/algorithm/vsag/include
cmake -B build-release -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DDISABLE_AVX512_FORCE=ON \
  -DDISABLE_AVX512VPOPCNTDQ_FORCE=ON \
  -DDISABLE_AMX_FORCE=ON \
  -DENABLE_TESTS=OFF \
  -DENABLE_TOOLS=OFF \
  -DENABLE_EXAMPLES=OFF \
  -DENABLE_MOCKIMPL=OFF \
  -DENABLE_PYBINDS=OFF
cmake --build build-release --parallel 16
```

```
cd /work/index_execution/algorithm/vsag
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

#### Faiss

```
cd /work/index_execution/algorithm/faiss/include
cmake -B build . \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_OPT_LEVEL=avx2 \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_EXTRAS=ON \
  -DBUILD_TESTING=OFF \
  -DBLA_VENDOR=Intel10_64_dyn \
  -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so \
  -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so

make -C build -j faiss_avx2
```

```
cd /work/index_execution/algorithm/faiss
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j
```

#### Ext-RaBitQ

```
cd /work/index_execution/algorithm/rabitq/include/thrid_party/faiss
cmake -B build . \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_OPT_LEVEL=avx2 \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_EXTRAS=ON \
  -DBUILD_TESTING=OFF \
  -DBLA_VENDOR=Intel10_64_dyn \
  -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so \
  -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so

make -C build -j faiss_avx2
```

```
cd /work/index_execution/algorithm/rabitq
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release && make -j
```

#### SAQ

```
cd /work/index_execution/algorithm/saq/include/thrid_party/faiss
cmake -B build . \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAISS_OPT_LEVEL=avx2 \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_PYTHON=OFF \
  -DFAISS_ENABLE_EXTRAS=ON \
  -DBUILD_TESTING=OFF \
  -DBLA_VENDOR=Intel10_64_dyn \
  -DBLAS_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so \
  -DLAPACK_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmkl_rt.so

make -C build -j faiss_avx2
```

```
cd /work/index_execution/algorithm/saq
cmake -B build . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```  

### Data
For index experiments, use embeddings generated in the previous section or download the pre-generated query/data embeddings we used in the paper:
https://drive.google.com/drive/folders/11SA0oTPzZAdNXUig_kzORHOKERk39V0F?usp=drive_link
