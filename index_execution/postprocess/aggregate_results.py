#!/usr/bin/env python3
import argparse, os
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

def _init_worker(knn, label_valid):
    global _KNN, _LABEL_SET
    _KNN = knn
    _LABEL_SET = [frozenset(map(int, r)) for r in label_valid]

def _read_tsv(tsv):
    usecols = ["build_params","search_params","K","algorithm","q_id","time","hops","cmps","neighbors"]
    dtypes = {"build_params":"string","search_params":"string","K":np.int32,"algorithm":"string",
              "q_id":np.int32,"time":np.float64,"hops":np.int32,"cmps":np.int32,"neighbors":"string"}
    return pd.read_csv(tsv, sep="\t", usecols=usecols, dtype=dtypes, engine="c",
                       low_memory=False, memory_map=True)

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

def _process_file(tsv_path: Path):
    df = _read_tsv(tsv_path)
    bp = df["build_params"].astype(str).to_numpy()
    sp = df["search_params"].astype(str).to_numpy()
    Ks = df["K"].to_numpy(); algo = df["algorithm"].astype(str).to_numpy()
    qid = df["q_id"].to_numpy(); tm = df["time"].to_numpy()
    hp = df["hops"].to_numpy(); cp = df["cmps"].to_numpy()
    nb = df["neighbors"].astype(str).to_numpy()

    res = {}
    for i in range(len(df)):
        K = int(Ks[i]); q = int(qid[i])
        pred = _parse_topk(nb[i], K)
        r_knn   = _recall_knn(pred, q, K)
        r_label = _recall_set(pred, _LABEL_SET[q]) if q < len(_LABEL_SET) else 0.0

        key = (bp[i], sp[i], K, algo[i])
        v = res.get(key)
        if v is None:
            v = [0.0,0.0,0.0,0.0,0.0,0]
            res[key] = v
        v[0] += float(tm[i]); v[1] += float(hp[i]); v[2] += float(cp[i])
        v[3] += r_knn;        v[4] += r_label;      v[5] += 1
    return res

def aggregate_results(folder_path, output_path, knn_path, label_path, workers):
    folder, output = Path(folder_path), Path(output_path)
    print(f"Loading knn from {knn_path}..."); knn = read_ibin(Path(knn_path)); print(f"knn shape: {knn.shape}")
    print(f"Loading ground truth (label) from {label_path}..."); label = np.load(Path(label_path)); print(f"Ground truth (label) shape: {label.shape}")

    label_valid = [row[row != -1] for row in label]
    tsvs = list(folder.rglob("*result*.tsv")); print(f"Found {len(tsvs)} TSV files")
    if not tsvs: return

    merged = {}
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(knn, label_valid),
        ) as ex:
            futs = [ex.submit(_process_file, p) for p in tsvs]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Processing"):
                part = fut.result()
                for k, v in part.items():
                    m = merged.get(k)
                    if m is None: merged[k] = v[:]
                    else:
                        for j in range(6): m[j] += v[j]
    else:
        _init_worker(knn, label_valid)
        for p in tqdm(tsvs, desc="Processing"):
            part = _process_file(p)
            for k, v in part.items():
                m = merged.get(k)
                if m is None: merged[k] = v[:]
                else:
                    for j in range(6): m[j] += v[j]

    rows = []
    for (b, s, K, a), vals in merged.items():
        t, h, c, kn, lb, n = vals
        if n <= 0: continue
        avg_t = t / n
        rows.append({
            "build_params": b,
            "search_params": s,
            "K": K,
            "algorithm": a,
            "hops": h / n,
            "cmps": c / n,
            "QPS": (1.0 / avg_t if avg_t > 0 else 0.0),
            "knn_recall": kn / n,
            "label_recall": lb / n,
            "time": avg_t,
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