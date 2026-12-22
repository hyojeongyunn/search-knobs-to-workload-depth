import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

ALPHAS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.90, 0.95, 0.99]
BASE_FRAC = 0.5
GROWTH = [1.2, 1.4, 1.6, 1.8, 2.0]
SEEDS = 3


def fbin_memmap(path):
    rows, cols = np.fromfile(path, dtype=np.int32, count=2)
    return np.memmap(path, dtype=np.float32, mode="r", offset=8, shape=(int(rows), int(cols)))


def k_hit(ranks, alpha):
    ranks = np.sort(ranks)
    need = int(math.ceil(alpha * len(ranks) - 1e-9))
    while need <= len(ranks) and float(np.float32(need / len(ranks))) < alpha:
        need += 1
    return int(ranks[need - 1])


def best_positive_sim(q, db, labels, device, block=4096):
    best = torch.full((q.shape[0],), -float("inf"), device=device)
    for s in range(0, q.shape[0], block):
        lab = labels[s:s + block]
        flat = np.unique(lab[lab >= 0])
        vecs = F.normalize(torch.from_numpy(np.asarray(db[flat], dtype=np.float32)).to(device), dim=1)
        col = {int(z): i for i, z in enumerate(flat)}
        sims = q[s:s + block] @ vecs.T
        for i in range(lab.shape[0]):
            cols = torch.tensor([col[int(z)] for z in lab[i] if z >= 0], device=device)
            best[s + i] = sims[i, cols].max()
    return best


def own_levels(n_items, pos, rng):
    level = np.full(n_items, len(GROWTH) + 2, dtype=np.int64)
    level[pos] = 0
    rest = rng.permutation(np.setdiff1d(np.arange(n_items), pos, assume_unique=True))
    cuts = [max(0, int(round(f * n_items)) - len(pos)) for f in [BASE_FRAC] + [BASE_FRAC * g for g in GROWTH]]
    prev = 0
    for l, c in enumerate(cuts, start=1):
        level[rest[prev:c]] = l
        prev = c
    return level, [len(pos) + c for c in cuts]


def foreign_levels(n_items, pos, n_foreign, rng):
    level = np.ones(n_items, dtype=np.int64)
    level[pos] = 0
    n_add = [int(round((g - 1.0) * n_items)) for g in GROWTH]
    flevel = np.full(n_foreign, len(GROWTH) + 2, dtype=np.int64)
    perm = rng.permutation(n_foreign)
    prev = 0
    for l, c in enumerate(n_add, start=2):
        flevel[perm[prev:c]] = l
        prev = c
    return level, flevel, [n_items] + [n_items + c for c in n_add]


def count_closer(q, best, sources, n_levels, device, db_block=500_000, q_block=1024):
    counts = torch.zeros((q.shape[0], n_levels), dtype=torch.float64, device=device)
    for arr, level in sources:
        for s in range(0, arr.shape[0], db_block):
            blk = F.normalize(torch.from_numpy(np.asarray(arr[s:s + db_block], dtype=np.float32)).to(device), dim=1)
            lev = torch.from_numpy(level[s:s + db_block]).to(device)
            onehot = F.one_hot(lev, n_levels + 1)[:, :n_levels].to(torch.float32)
            for t in range(0, q.shape[0], q_block):
                closer = (q[t:t + q_block] @ blk.T > best[t:t + q_block, None]).to(torch.float32)
                counts[t:t + q_block] += (closer @ onehot).to(torch.float64)
    return counts.to(torch.int64).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="K_hit(alpha) while the database grows from M_0 to 2 M_0")
    parser.add_argument("--base_file", required=True, help="Database .fbin")
    parser.add_argument("--query_file", required=True, help="Query .fbin")
    parser.add_argument("--label_path", required=True, help="t2i_labels.npy or i2t_labels.npy")
    parser.add_argument("--foreign_file", default=None,
                        help="Grow the full database with the rows of this .fbin instead of from half of it")
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    db, queries = fbin_memmap(args.base_file), fbin_memmap(args.query_file)
    labels = np.load(args.label_path)
    n = min(queries.shape[0], labels.shape[0])
    labels = labels[:n]
    q = F.normalize(torch.from_numpy(np.array(queries[:n], dtype=np.float32)).to(device), dim=1)
    best = best_positive_sim(q, db, labels, device)
    pos = np.unique(labels[labels >= 0])
    foreign = fbin_memmap(args.foreign_file) if args.foreign_file else None

    measured = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        if foreign is None:
            level, M = own_levels(db.shape[0], pos, rng)
            sources = [(db, level)]
        else:
            level, flevel, M = foreign_levels(db.shape[0], pos, foreign.shape[0], rng)
            sources = [(db, level), (foreign, flevel)]
        counts = count_closer(q, best, sources, len(GROWTH) + 2, device)
        ranks = 1 + counts[:, :1] + np.cumsum(counts[:, 1:], axis=1)
        measured.append([[k_hit(ranks[:, l], a) for l in range(ranks.shape[1])] for a in ALPHAS])

    measured = np.array(measured)
    result = {"M": M, "k_hit": {}}
    for i, a in enumerate(ALPHAS):
        mean = measured[:, i].mean(axis=0)
        result["k_hit"][str(a)] = {"per_seed": measured[:, i].tolist(), "mean": mean.tolist(),
                                   "rescaled": [mean[0] * m / M[0] for m in M]}
        print(f"alpha={a}: measured {[round(x) for x in mean]}, rescaled {[round(mean[0] * m / M[0]) for m in M]}")
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
