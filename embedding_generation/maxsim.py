import argparse
import os

import numpy as np
import torch
import triton
import triton.language as tl

from utils import read_multi_vector, write_ibin

MAX_GRID_Y = 65535


@triton.jit
def _maxsim_kernel(Q, DOCS, STARTS, LENS, OUT, n_tok, n_docs, D: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    j = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None] * D + offs_k[None, :], mask=offs_m[:, None] < n_tok, other=0.0)
    start = tl.load(STARTS + j)
    length = tl.load(LENS + j)
    best = tl.full([BLOCK_M], float("-inf"), tl.float32)
    for p0 in range(0, length, BLOCK_N):
        offs_n = p0 + tl.arange(0, BLOCK_N)
        valid = offs_n < length
        d = tl.load(DOCS + (start + offs_n)[:, None] * D + offs_k[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(d))
        s = tl.where(valid[None, :], s, float("-inf"))
        best = tl.maximum(best, tl.max(s, axis=1))
    tl.store(OUT + offs_m * n_docs + j, best, mask=offs_m < n_tok)


def maxsim_tokens(q_tok, docs, starts, lens, block_n):
    n_tok, D = q_tok.shape
    n_docs = starts.numel()
    out = torch.empty((n_tok, n_docs), dtype=torch.float32, device=q_tok.device)
    grid = (triton.cdiv(n_tok, 64), n_docs)
    _maxsim_kernel[grid](q_tok, docs, starts, lens, out, n_tok, n_docs, D=D, BLOCK_M=64, BLOCK_N=block_n,
                         num_warps=4, num_stages=2)
    return out


def pack_queries(vectors, offsets, qidx):
    lens = offsets[qidx + 1] - offsets[qidx]
    T, D = int(lens.max()), vectors.shape[1]
    flat = np.zeros((len(qidx), T, D), dtype=np.float16)
    mask = np.zeros((len(qidx), T), dtype=np.float32)
    for r, (q, n) in enumerate(zip(qidx, lens)):
        flat[r, :n] = vectors[offsets[q]:offsets[q] + n]
        mask[r, :n] = 1.0
    return flat.reshape(-1, D), mask, T


def doc_chunks(offsets, max_rows):
    chunks, i0, N = [], 0, len(offsets) - 1
    while i0 < N:
        i1 = int(np.searchsorted(offsets, offsets[i0] + max_rows, side="right")) - 1
        i1 = min(max(i1, i0 + 1), i0 + MAX_GRID_Y, N)
        chunks.append((i0, i1))
        i0 = i1
    return chunks


def search(device, docs_prefix, queries_prefix, qidx, k, chunk_rows, q_block, block_n, out_path):
    torch.cuda.set_device(device)
    docs, doff = read_multi_vector(docs_prefix)
    queries, qoff = read_multi_vector(queries_prefix)
    q_flat, q_mask, T = pack_queries(queries, qoff, qidx)
    q_all = torch.from_numpy(q_flat).to(device)
    m_all = torch.from_numpy(q_mask).to(device)
    nq, N = len(qidx), len(doff) - 1
    scores = torch.empty((nq, N), dtype=torch.float32).pin_memory()
    for i0, i1 in doc_chunks(doff, chunk_rows):
        chunk = torch.from_numpy(np.array(docs[doff[i0]:doff[i1]])).to(device)
        starts = torch.from_numpy((doff[i0:i1] - doff[i0]).astype(np.int32)).to(device)
        lens = torch.from_numpy((doff[i0 + 1:i1 + 1] - doff[i0:i1]).astype(np.int32)).to(device)
        qb = max(1, min(q_block, (1 << 30) // (T * (i1 - i0) * 4)))
        for qs in range(0, nq, qb):
            qe = min(qs + qb, nq)
            tok = maxsim_tokens(q_all[qs * T:qe * T], chunk, starts, lens, block_n)
            scores[qs:qe, i0:i1].copy_((tok.view(qe - qs, T, -1) * m_all[qs:qe, :, None]).sum(1), non_blocking=True)
    torch.cuda.synchronize(device)
    ids = np.empty((nq, min(k, N)), dtype=np.uint32)
    rows = max(1, (2 << 30) // (N * 16))
    for qs in range(0, nq, rows):
        block = scores[qs:qs + rows].to(device)
        ids[qs:qs + rows] = torch.topk(block, ids.shape[1], dim=1, sorted=True).indices.cpu().numpy()
    np.save(out_path, ids)


def main():
    ap = argparse.ArgumentParser(description="Exact MaxSim top-K neighbors of multi-vector embeddings")
    ap.add_argument("--emb_dir", required=True, help="encoders.py --output_dir of a late-interaction model")
    ap.add_argument("--direction", choices=["t2i", "i2t"], default="t2i")
    ap.add_argument("--K", type=int, default=50000)
    ap.add_argument("--devices", default=",".join(f"cuda:{i}" for i in range(torch.cuda.device_count())))
    ap.add_argument("--chunk_rows", type=int, default=2_000_000, help="Document vectors per GPU chunk")
    ap.add_argument("--q_block", type=int, default=512, help="Queries per kernel launch")
    args = ap.parse_args()

    if args.direction == "t2i":
        docs, queries, block_n = "data/image_mv", "query/text_mv", 64
    else:
        docs, queries, block_n = "data/text_mv", "query/image_mv", 32
    docs, queries = os.path.join(args.emb_dir, docs), os.path.join(args.emb_dir, queries)
    n_queries = len(np.load(queries + "_offsets.npy")) - 1
    devices = args.devices.split(",")
    shards = [s for s in np.array_split(np.arange(n_queries), len(devices)) if len(s)]
    parts = [os.path.join(args.emb_dir, f".maxsim_{args.direction}_{r}.npy") for r in range(len(shards))]

    ctx = torch.multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=search, args=(devices[r], docs, queries, shards[r], args.K, args.chunk_rows,
                                               args.q_block, block_n, parts[r])) for r in range(len(shards))]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise SystemExit(f"a search process failed (exit {p.exitcode})")
    ids = np.concatenate([np.load(p) for p in parts])
    for p in parts:
        os.remove(p)
    out = os.path.join(args.emb_dir, f"{args.direction}_all_nns.ibin")
    write_ibin(out, ids)
    print(f"Saved {out} with shape {ids.shape}")


if __name__ == "__main__":
    main()
