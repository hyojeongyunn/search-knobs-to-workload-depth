#!/usr/bin/env python3
import argparse, multiprocessing, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
from tqdm import tqdm

_KNN = None
_LABEL_SET = None

def read_ibin(path: Path):
    with open(path, "rb") as f:
        npts, ndims = np.fromfile(f, dtype=np.int32, count=2)
        ids = np.fromfile(f, dtype=np.uint32, count=int(npts) * int(ndims)).reshape(npts, ndims)
        return ids

REQUIRED_COLS = ["build_params","search_params","K","algorithm","q_id","group_time","hops","cmps","neighbors","num_threads"]

_TARGET_RANGE_BYTES = 64 * 1024 * 1024

def _read_header(tsv):
    with open(tsv, "rb") as f:
        line = f.readline()
        data_start = f.tell()
    names = line.decode("utf-8").rstrip("\r\n").split("\t")
    ix = {n: i for i, n in enumerate(names)}
    missing = [c for c in REQUIRED_COLS if c not in ix]
    if missing:
        raise ValueError(f"{tsv}: missing columns {missing}; found {names}")
    return ix, data_start

def _split_ranges(tsv, data_start, workers):
    size = os.path.getsize(tsv)
    span = size - data_start
    if span <= 0: return []
    nparts = max(workers * 2, span // _TARGET_RANGE_BYTES)
    nparts = max(1, min(int(nparts), 8192))
    step = max(1, span // nparts)
    bounds = [data_start]
    with open(tsv, "rb") as f:
        for i in range(1, nparts):
            pos = data_start + i * step
            if pos >= size: break
            f.seek(pos)
            f.readline()
            pos = f.tell()
            if bounds[-1] < pos < size:
                bounds.append(pos)
    bounds.append(size)
    return [(bounds[i], bounds[i+1]) for i in range(len(bounds) - 1)]

def _parse_topk(s, K):
    if s is None: return np.empty(0, np.int64)
    s = str(s).strip()
    if not s or s.lower()=="nan": return np.empty(0, np.int64)
    if s[0]=="[" and s[-1]=="]": s = s[1:-1]
    if K <= 512:
        parts = s.split(",", K)
        if len(parts) > K: parts = parts[:K]
        out = np.empty(len(parts), np.int64)
        for i,p in enumerate(parts): out[i] = int(p)
        return out
    return np.fromstring(s, sep=",", dtype=np.int64)[:K]

def _recall_set(pred_top, gt_set):
    if not gt_set:
        return 0.0
    return float(bool((set(pred_top) & set(gt_set)) - {-1}))

def _recall_knn(pred_top, qid, K):
    if K <= 0 or qid >= _KNN.shape[0]: return 0.0
    gt = _KNN[qid, :K]
    if gt.size == 0: return 0.0
    pred_u = np.unique(pred_top)
    return float(np.isin(pred_u, gt).sum()) / float(gt.size)

def _process_range(task):
    tsv_path, start, end, ix = task
    if _KNN is None or _LABEL_SET is None:
        raise RuntimeError("worker has no ground truth: the pool must use the 'fork' start method")
    BP, SP, KC, AL = ix["build_params"], ix["search_params"], ix["K"], ix["algorithm"]
    QI, GT, HP, CP = ix["q_id"], ix["group_time"], ix["hops"], ix["cmps"]
    NB, NT = ix["neighbors"], ix["num_threads"]
    ncol = max(ix.values()) + 1
    nlab = len(_LABEL_SET)

    res = {}
    with open(tsv_path, "rb") as f:
        f.seek(start)
        pos = start
        while pos < end:
            raw = f.readline()
            if not raw: break
            pos += len(raw)
            fl = raw.rstrip(b"\r\n").split(b"\t")
            if len(fl) < ncol: continue

            K = int(fl[KC]); q = int(fl[QI])
            pred = _parse_topk(fl[NB].decode(), K)
            r_knn   = _recall_knn(pred, q, K)
            r_label = _recall_set(pred, _LABEL_SET[q]) if q < nlab else 0.0

            key = (fl[BP].decode(), fl[SP].decode(), K, fl[AL].decode(), int(fl[NT]))
            v = res.get(key)
            if v is None:
                v = [0.0,0.0,0.0,0.0,0.0,0]
                res[key] = v
            v[0] += float(fl[GT]); v[1] += float(fl[HP]); v[2] += float(fl[CP])
            v[3] += r_knn;         v[4] += r_label;      v[5] += 1
    return res

def aggregate_results(folder_path, output_path, knn_path, label_path, workers):
    global _KNN, _LABEL_SET
    folder, output = Path(folder_path), Path(output_path)
    print(f"Loading knn from {knn_path}..."); knn = read_ibin(Path(knn_path)); print(f"knn shape: {knn.shape}")
    print(f"Loading ground truth (label) from {label_path}..."); label = np.load(Path(label_path)); print(f"Ground truth (label) shape: {label.shape}")

    label_valid = [row[row != -1] for row in label]
    _KNN = knn
    _LABEL_SET = [frozenset(map(int, r)) for r in label_valid]

    tsvs = list(folder.rglob("*result*.tsv")); print(f"Found {len(tsvs)} TSV files")
    if not tsvs: return

    tasks = []
    for p in tsvs:
        ix, data_start = _read_header(p)
        for s_off, e_off in _split_ranges(p, data_start, workers):
            tasks.append((str(p), s_off, e_off, ix))
    print(f"Split into {len(tasks)} byte ranges for {workers} worker(s)")

    merged = {}
    def _merge(part):
        for k, v in part.items():
            m = merged.get(k)
            if m is None: merged[k] = v[:]
            else:
                for j in range(6): m[j] += v[j]

    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("fork"),
        ) as ex:
            futs = [ex.submit(_process_range, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Processing"):
                _merge(fut.result())
    else:
        for t in tqdm(tasks, desc="Processing"):
            _merge(_process_range(t))

    rows = []
    for (b, s, K, a, nt), vals in merged.items():
        t, h, c, kn, lb, n = vals
        if n <= 0: continue
        avg_t = t / n
        rows.append({
            "build_params": b,
            "search_params": s,
            "K": K,
            "algorithm": a,
            "num_threads": nt,
            "hops": h / n,
            "cmps": c / n,
            "QPS": (n / avg_t if avg_t > 0 else 0.0),
            "knn_recall": kn / n,
            "label_recall": lb / n,
            "group_time": avg_t,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        print("No rows aggregated.")
        return

    df = df.sort_values(["build_params", "search_params"])
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, sep="\t", index=False, float_format="%.9f")
    print(f"\nAggregated results saved to {output}")
    print(f"Total configurations: {len(df)}")
    print("\nSample results:")
    print(df.head().to_string())

def main():
    ap = argparse.ArgumentParser(description="Aggregate TSV results fast")
    ap.add_argument("--folder_path", required=True)
    ap.add_argument("--output_path", required=True)
    ap.add_argument("--knn_path", required=True)
    ap.add_argument("--label_path", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    aggregate_results(a.folder_path, a.output_path, a.knn_path, a.label_path, max(1, a.workers))

if __name__ == "__main__":
    main()