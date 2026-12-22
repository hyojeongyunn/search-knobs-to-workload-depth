#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import yaml

def read_fbin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n, d = np.fromfile(f, dtype=np.int32, count=2)
        data = np.fromfile(f, dtype=np.float32, count=int(n) * int(d))
    return data.reshape(int(n), int(d))

def write_fbin(path: Path, x: np.ndarray) -> None:
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    with open(path, "wb") as f:
        np.array([n, d], dtype=np.uint32).tofile(f)
        x.tofile(f)

def read_groundtruth_ids(path: Path, k: int) -> np.ndarray:
    with open(path, "rb") as f:
        npts, gt_k = np.fromfile(f, dtype=np.int32, count=2)
        if gt_k < k:
            raise ValueError(f"gt K={gt_k} smaller than requested k={k}")
        ids = np.fromfile(f, dtype=np.uint32, count=int(npts) * int(gt_k))
    ids = ids.reshape(int(npts), int(gt_k))
    return ids[:, :k].astype(np.int64)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--nn_file", required=True, type=Path,
                   help="compute_groundtruth output: xb queries over xt base.")
    p.add_argument("-k", "--anchor_num", type=int, default=15)
    args = p.parse_args()

    config_path = args.config.resolve()
    cfg_dir = config_path.parent
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if "fused_data" not in cfg:
        raise KeyError("config is missing the 'fused_data' field")

    xb_path = (cfg_dir / cfg["data"]).resolve()
    xt_path = (cfg_dir / cfg["learn_queries"]).resolve()
    fused_path = (cfg_dir / cfg["fused_data"]).resolve()

    print(f"[cdmg] xb (data)          = {xb_path}")
    print(f"[cdmg] xt (learn_queries) = {xt_path}")
    print(f"[cdmg] nn_file            = {args.nn_file}")
    print(f"[cdmg] anchor_num (k)     = {args.anchor_num}")
    print(f"[cdmg] fused_data    ->    {fused_path}")

    xb = read_fbin(xb_path)
    xt = read_fbin(xt_path)
    I = read_groundtruth_ids(args.nn_file, args.anchor_num)

    if I.shape[0] != xb.shape[0]:
        raise ValueError(
            f"nn rows ({I.shape[0]}) != xb rows ({xb.shape[0]}); "
            "compute_groundtruth must be run with query_file=xb, base_file=xt"
        )

    aux = xt[I].mean(axis=1)
    xb_fusion = (xb + aux).astype(np.float32)

    fused_path.parent.mkdir(parents=True, exist_ok=True)
    write_fbin(fused_path, xb_fusion)
    print(f"[cdmg] wrote fused base: shape={xb_fusion.shape} -> {fused_path}")

if __name__ == "__main__":
    main()
