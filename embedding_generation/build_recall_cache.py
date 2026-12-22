import argparse
from pathlib import Path
import numpy as np


def read_ibin_ids_memmap(path: Path):
    path = Path(path)
    with open(path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=2)
        if header.size != 2:
            raise ValueError(f"Bad ibin header: {path}")
        npts, dim = int(header[0]), int(header[1])
    offset = 8
    ids = np.memmap(path, mode="r", dtype=np.uint32, offset=offset, shape=(npts, dim))
    return ids, npts, dim


def load_label_sets(label_path: Path):
    label = np.load(Path(label_path)).astype(np.int64, copy=False)
    if label.ndim != 2:
        raise ValueError(f"label must be 2D (nq, L). got {label.shape}")
    lens = (label != -1).sum(axis=1).astype(np.int64)
    return label, lens


def compute_recall_curve_from_ids(
    ids_mm: np.ndarray,
    label: np.ndarray,
    lens: np.ndarray,
    block_q: int = 8192,
):
    Q, Kmax = ids_mm.shape
    if label.shape[0] != Q:
        raise ValueError(f"Q mismatch: ids Q={Q}, label Q={label.shape[0]}")

    valid = (lens > 0)
    denom = int(valid.sum())
    if denom == 0:
        raise ValueError("No valid queries with non-empty label_set.")

    rank_hist = np.zeros(Kmax + 2, dtype=np.int64)
    L = label.shape[1]

    for qs in range(0, Q, block_q):
        qe = min(qs + block_q, Q)
        ids = np.asarray(ids_mm[qs:qe], dtype=np.int64)
        lbl = label[qs:qe]
        vmsk = valid[qs:qe]

        if not vmsk.any():
            continue
        ids_v = ids[vmsk]
        lbl_v = lbl[vmsk]
        Bv, K = ids_v.shape

        best_rank = np.full(Bv, K + 1, dtype=np.int64)
        for j in range(L):
            idx = lbl_v[:, j]
            m = (idx != -1)
            if not m.any():
                continue
            eq = (ids_v[m] == idx[m, None])
            has = eq.any(axis=1)
            first = eq.argmax(axis=1) + 1
            rj = np.where(has, first, K + 1).astype(np.int64)
            best_rank[m] = np.minimum(best_rank[m], rj)

        rank_hist += np.bincount(best_rank, minlength=Kmax + 2)

    cum = np.cumsum(rank_hist[1:Kmax + 1], dtype=np.int64)
    mean_recall = cum.astype(np.float64) / float(denom)
    Ks = np.arange(1, Kmax + 1, dtype=np.int64)
    return Ks, mean_recall, denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids_ibin", required=True, help="DiskANN truthset .ibin (ids-only, sorted)")
    ap.add_argument("--label_npy", required=True, help="label.npy (nq, L) with -1 padding")
    ap.add_argument("--out_npz", required=True, help="output cache .npz (Ks, recall, meta)")
    ap.add_argument("--block_q", type=int, default=8192, help="queries per block (RAM vs speed)")
    ap.add_argument("--tag", default="", help="optional tag string to store in cache")
    args = ap.parse_args()

    ids_mm, Q, Kmax = read_ibin_ids_memmap(Path(args.ids_ibin))
    label, lens = load_label_sets(Path(args.label_npy))

    Ks, recall, denom = compute_recall_curve_from_ids(ids_mm, label, lens, block_q=args.block_q)

    out = Path(args.out_npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        Ks=Ks,
        recall=recall.astype(np.float32),
        Q=np.int64(Q),
        Kmax=np.int64(Kmax),
        valid_queries=np.int64(denom),
        tag=np.array(args.tag, dtype=object),
        ids_ibin=str(Path(args.ids_ibin)),
        label_npy=str(Path(args.label_npy)),
    )
    print(f"[done] saved cache: {out}")
    print(f"[info] Q={Q}, Kmax={Kmax}, valid_queries={denom}")


if __name__ == "__main__":
    main()
