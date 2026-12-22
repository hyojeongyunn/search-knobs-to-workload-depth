#!/usr/bin/env python3
import argparse
import ctypes
import struct
import sys
import tempfile
import time

import numpy as np
import scann

def _force_avx2_only():
    so_path = scann.scann_ops_pybind.scann_pybind.__file__
    lib = ctypes.CDLL(so_path)

    _SYM = {
        "avx2":        "_ZN14research_scann14flags_internal15should_use_avx2E",
        "avx512":      "_ZN14research_scann14flags_internal17should_use_avx512E",
        "avx512_vnni": "_ZN14research_scann14flags_internal22should_use_avx512_vnniE",
        "amx":         "_ZN14research_scann14flags_internal14should_use_amxE",
    }

    def _set(name, value):
        try:
            flag = ctypes.c_bool.in_dll(lib, _SYM[name])
            old = flag.value
            flag.value = value
            if old != value:
                print(f"[SIMD] {name}: {old} -> {value}")
        except ValueError:
            print(f"[SIMD] WARNING: symbol for {name} not found in .so")

    _set("avx2", True)
    _set("avx512", False)
    _set("avx512_vnni", False)
    _set("amx", False)

    avx2 = ctypes.c_bool.in_dll(lib, _SYM["avx2"])
    avx512 = ctypes.c_bool.in_dll(lib, _SYM["avx512"])
    print(f"[SIMD] Running with: avx2={avx2.value}, avx512={avx512.value}")

_force_avx2_only()

def _extract_centroids(pb_path):
    with open(pb_path, "rb") as f:
        raw = f.read()

    def _dec_varint(data, pos):
        result, shift = 0, 0
        while True:
            b = data[pos]; result |= (b & 0x7F) << shift
            pos += 1; shift += 7
            if not (b & 0x80):
                break
        return result, pos

    def _dec_fields(data):
        pos, fields = 0, []
        while pos < len(data):
            tag, pos = _dec_varint(data, pos)
            wt = tag & 0x7
            if wt == 0:
                val, pos = _dec_varint(data, pos)
            elif wt == 2:
                length, pos = _dec_varint(data, pos)
                val = data[pos:pos + length]; pos += length
            elif wt == 5:
                val = data[pos:pos + 4]; pos += 4
            elif wt == 1:
                val = data[pos:pos + 8]; pos += 8
            else:
                break
            fields.append((tag >> 3, wt, val))
        return fields

    top = _dec_fields(raw)
    tree_wrapper = _dec_fields(top[1][2])
    root_node = _dec_fields(tree_wrapper[0][2])
    centroids = []
    for fn, wt, val in _dec_fields(root_node[0][2]):
        if fn == 1 and wt == 2:
            inner = _dec_fields(val)
            centroids.append(
                np.frombuffer(inner[0][2], dtype=np.float64).astype(np.float32)
            )
    return np.array(centroids)

def read_bin_metadata(path):
    with open(path, "rb") as f:
        npts, dim = struct.unpack("II", f.read(8))
    return npts, dim

def load_bin_data(path, npts, dim):
    with open(path, "rb") as f:
        f.seek(8)
        data = np.frombuffer(f.read(npts * dim * 4), dtype=np.float32)
    return data.reshape(npts, dim)

def parse_k_spec(spec: str):
    groups = [g for g in spec.split(";") if g.strip()]
    if not groups:
        raise ValueError("empty --leaves_spec")
    result = []
    for g in groups:
        if ":" not in g:
            raise ValueError(f"spec group missing ':' -> '{g}'")
        k_str, vs_str = g.split(":", 1)
        k = int(k_str)
        if k <= 0:
            raise ValueError(f"K must be > 0 in spec group: {g}")
        values = [int(v) for v in vs_str.split(",") if v.strip()]
        if not values:
            raise ValueError(f"empty value list for K={k}")
        if any(v <= 0 for v in values):
            raise ValueError(f"values must be > 0 in spec group: {g}")
        result.append((k, values))
    return result

def main():
    parser = argparse.ArgumentParser(description="ScaNN benchmark (multi-K)")
    parser.add_argument("--data", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--tsv_out", required=True)
    parser.add_argument("--dist", default="ip", choices=["ip", "l2"])
    parser.add_argument("--num_leaves", type=int, required=True)
    parser.add_argument("--num_leaves_to_search", type=int, required=True,
                        help="Default leaves_to_search used during training")
    parser.add_argument("--training_threads", type=int, default=0)
    parser.add_argument("--leaves_spec", type=str, required=True,
                        help='Spec "K1:v1,v2,...;K2:v1,v2,...;..."')
    parser.add_argument("--anisotropic_threshold", type=str, default="0.2",
                        help="anisotropic_quantization_threshold, or 'nan' (default 0.2)")
    args = parser.parse_args()

    try:
        k_spec = parse_k_spec(args.leaves_spec)
    except ValueError as e:
        print(f"Error parsing --leaves_spec: {e}", file=sys.stderr)
        return 1

    data_npts, data_dim = read_bin_metadata(args.data)
    query_npts, query_dim = read_bin_metadata(args.query)
    if data_dim != query_dim:
        print(f"Error: data dim ({data_dim}) != query dim ({query_dim})",
              file=sys.stderr)
        return 1

    print(f"Data:  {data_npts} points, {data_dim} dims")
    print(f"Query: {query_npts} points, {query_dim} dims")
    print("K spec:")
    for k, values in k_spec:
        print(f"  K={k} -> leaves_to_search: {values}")

    data = load_bin_data(args.data, data_npts, data_dim)
    queries = load_bin_data(args.query, query_npts, query_dim)

    distance_measure = "dot_product" if args.dist == "ip" else "squared_l2"
    train_K = max(k for k, _ in k_spec)
    if args.anisotropic_threshold.strip().lower() in ("nan", "none", "off"):
        anisotropic_threshold = float("nan")
        anisotropic_text = "nan"
    else:
        anisotropic_threshold = float(args.anisotropic_threshold)
        if not anisotropic_threshold > 0:
            print("Error: --anisotropic_threshold must be > 0 or 'nan'", file=sys.stderr)
            return 1
        anisotropic_text = args.anisotropic_threshold.strip()
    print(f"Building ScaNN index: num_leaves={args.num_leaves}, "
          f"num_leaves_to_search={args.num_leaves_to_search}, "
          f"dist={distance_measure}, train_K={train_K}, "
          f"anisotropic_threshold={anisotropic_text}")

    build_start = time.perf_counter()
    searcher = (
        scann.scann_ops_pybind.builder(data, train_K, distance_measure)
        .set_n_training_threads(args.training_threads)
        .tree(
            num_leaves=args.num_leaves,
            num_leaves_to_search=args.num_leaves_to_search,
            training_sample_size=min(data_npts, 250000),
        )
        .score_ah(dimensions_per_block=2,
                  anisotropic_quantization_threshold=anisotropic_threshold)
        .build()
    )
    build_ms = (time.perf_counter() - build_start) * 1000
    print(f"Index built in {build_ms:.0f} ms")

    with tempfile.TemporaryDirectory() as tmpdir:
        searcher.serialize(tmpdir)

        dp2token = np.load(f"{tmpdir}/datapoint_to_token.npy")
        leaf_sizes = np.bincount(dp2token, minlength=args.num_leaves)

        centroids = _extract_centroids(f"{tmpdir}/serialized_partitioner.pb")
    print(f"Extracted {len(centroids)} centroids, "
          f"leaf sizes: min={leaf_sizes.min()} max={leaf_sizes.max()} "
          f"mean={leaf_sizes.mean():.0f}")

    build_params = (
        f"num_leaves:{args.num_leaves}, "
        f"num_leaves_to_search:{args.num_leaves_to_search}, "
        f"anisotropic_threshold:{anisotropic_text}"
    )

    total_searches = sum(query_npts * len(values) for _, values in k_spec)
    search_count = 0

    print(f"Searching {query_npts} queries across {len(k_spec)} K groups "
          f"({total_searches} total searches)...")

    if args.dist == "l2":
        centroid_sq = np.sum(centroids ** 2, axis=1)

    query_cmps_cache = {}

    def get_query_cmps(leaves: int) -> np.ndarray:
        if leaves in query_cmps_cache:
            return query_cmps_cache[leaves]
        num_leaves = len(centroids)
        if leaves >= num_leaves:
            qc = np.full(query_npts, leaf_sizes.sum(), dtype=np.int64)
        else:
            if args.dist == "ip":
                all_scores = queries @ centroids.T
                top_idx = np.argpartition(-all_scores, leaves, axis=1)[:, :leaves]
            else:
                all_scores = queries @ centroids.T
                all_dists = centroid_sq[np.newaxis, :] - 2.0 * all_scores
                top_idx = np.argpartition(all_dists, leaves, axis=1)[:, :leaves]

            qc = np.array(
                [leaf_sizes[top_idx[i]].sum() for i in range(query_npts)],
                dtype=np.int64,
            )
        query_cmps_cache[leaves] = qc
        return qc

    with open(args.tsv_out, "w") as out:
        out.write("build_params\tsearch_params\tK\tq_id\t"
                  "algorithm\ttime\thops\tcmps\tneighbors\n")

        for K, leaves_values in k_spec:
            for leaves in leaves_values:
                search_params = f"leaves_to_search:{leaves}"
                print(f"\nTesting K={K}, leaves_to_search={leaves} ...")

                query_cmps = get_query_cmps(leaves)

                for q_id in range(query_npts):
                    q = queries[q_id]

                    t0 = time.perf_counter()
                    idx, dist = searcher.search(
                        q,
                        final_num_neighbors=K,
                        leaves_to_search=leaves,
                    )
                    elapsed = time.perf_counter() - t0

                    cmps = int(query_cmps[q_id])
                    idx = idx.astype(np.int64)
                    if len(idx) < K:
                        idx = np.concatenate([idx, np.full(K - len(idx), -1, dtype=np.int64)])
                    neighbors = ",".join(str(int(i)) for i in idx)
                    out.write(f"{build_params}\t{search_params}\t{K}\t{q_id}\t"
                              f"scann\t{elapsed:.9f}\t{leaves}\t{cmps}\t{neighbors}\n")

                    search_count += 1
                    if (q_id + 1) % 100 == 0 or q_id == query_npts - 1:
                        print(f"  Processed {q_id + 1}/{query_npts} queries "
                              f"({search_count}/{total_searches} total)",
                              end="\r", flush=True)
                print()

    print(f"\nDone! Results written to {args.tsv_out}")
    return 0

if __name__ == "__main__":
    sys.exit(main() or 0)
