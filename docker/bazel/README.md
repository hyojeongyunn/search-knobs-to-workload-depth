# docker/bazel — build container for index_execution/algorithm_multithread/scann

ScaNN 1.4.2 must be built from source with Bazel (upstream prescribes
Bazel 7.x + Clang 19). The experiment image (root `Dockerfile`) has neither,
so this separate image provides them. It mounts the repository at `/work`
like the experiment container and keeps the Bazel cache in a named volume so
rebuilding the container does not refetch dependencies.

```bash
# from the repository root
docker compose -f docker/bazel/docker-compose.yml up -d --build   # first time: ~5-10 min
docker exec -it experiment-bazel bash

# inside the container
cd /work/index_execution/algorithm_multithread/scann
bash build.sh              # 20-40 min on first build (protobuf, abseil, highway...)
ls -l build/main
```

Run experiments from this container too (it has `yq`, same as the experiment container):

```bash
cd /work/index_execution
bash script/coco-multithread/scann.sh \
  data/coco/clip_laion_vitb_32/t2i_config.yaml \
  data/coco/clip_laion_vitb_32/index_parameter.yaml
```

The binary links clang's `libomp.so.5` dynamically, which the experiment container does
not have, so keep the scann runs in this container.

Troubleshooting

- `--features=thin_lto` rejected by the toolchain: `bash build.sh --no-lto`.
- Bazel version complaints: edit `scann/include/.bazelversion`
  (bazelisk downloads whatever is pinned there).
- `local_runtime_repo` fails: it needs `python` with headers on PATH
  (`python3-dev` is installed and `/usr/bin/python` symlinked in the image).
