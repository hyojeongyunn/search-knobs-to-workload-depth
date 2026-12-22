import argparse
import asyncio
import csv
import json
import math
import os
import time

import aiohttp
import numpy as np

MODEL = "qwen3-vl-reranker"
INSTRUCTION = "Retrieve images relevant to the user's query."
QUERY_TEMPLATE = (
    "<instruction>{instruction}</instruction>\n"
    "<query>{query}</query>\n"
    "<document>{document}</document>"
)


async def post(session, url, body):
    for attempt in range(4):
        try:
            async with session.post(url, json=body) as r:
                if r.status == 200:
                    return await r.json()
                error = f"HTTP {r.status}: {(await r.text())[:300]}"
        except Exception as e:
            error = repr(e)
        await asyncio.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"{url}: {error}")


class Reranker:

    def __init__(self, urls, image_root, files, yes_id, no_id, batch_size):
        self.urls = urls
        self.image_root = image_root
        self.files = files
        self.yes_id, self.no_id = yes_id, no_id
        self.batch_size = batch_size

    def body(self, text, cid):
        image = "file://" + os.path.join(self.image_root, "images", self.files[cid])
        return {
            "model": MODEL,
            "messages": [{"role": "user", "content": [{"type": "text", "text": text},
                                                      {"type": "image_url", "image_url": {"url": image}}]}],
            "max_tokens": 1, "temperature": 0.0, "logprobs": True, "top_logprobs": 20,
            "logit_bias": {str(self.yes_id): 100.0, str(self.no_id): 100.0},
            "add_generation_prompt": False, "return_tokens_as_token_ids": True,
        }

    def score(self, resp):
        top = {t["token"]: t["logprob"] for t in resp["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
        diff = top[f"token_id:{self.yes_id}"] - top[f"token_id:{self.no_id}"]
        return 1.0 / (1.0 + math.exp(-diff)), resp["usage"]["prompt_tokens"]

    async def rerank(self, session, text, cids):
        n = len(self.urls)

        async def shard(i):
            sem = asyncio.Semaphore(self.batch_size)

            async def one(cid):
                async with sem:
                    return self.score(await post(session, f"{self.urls[i]}/v1/chat/completions", self.body(text, cid)))
            return await asyncio.gather(*[one(c) for c in cids[i::n]])

        t0 = time.perf_counter()
        parts = await asyncio.gather(*[shard(i) for i in range(n)])
        scores, tokens = np.empty(len(cids)), np.empty(len(cids))
        for i, part in enumerate(parts):
            scores[i::n] = [s for s, _ in part]
            tokens[i::n] = [t for _, t in part]
        np.argsort(-scores, kind="stable")
        return (time.perf_counter() - t0) * 1000.0, tokens.mean()


async def run(args):
    with open(os.path.join(args.manifest_dir, "manifest.json")) as f:
        manifest = json.load(f)
    cands = np.load(os.path.join(args.manifest_dir, "candidates.npy"))
    with open(os.path.join(args.manifest_dir, "images.tsv")) as f:
        files = {int(c): name for c, name in (line.rstrip("\n").split("\t") for line in f)}
    texts = [QUERY_TEMPLATE.format(instruction=INSTRUCTION, query=q, document="<image>") for q in manifest["queries"]]
    urls = [u.rstrip("/") for u in args.urls.split(",")]
    raw_path = os.path.join(args.manifest_dir, "rerank_latency_raw.csv")
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            done = {(int(r["K"]), int(r["query"])) for r in csv.DictReader(f)}

    connector = aiohttp.TCPConnector(limit=0, limit_per_host=max(64, 2 * args.batch_size))
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=600)) as session:
        yes_id, no_id = [(await post(session, f"{urls[0]}/tokenize",
                                     {"model": MODEL, "prompt": t, "add_special_tokens": False}))["tokens"][-1]
                         for t in ("yes", "no")]
        reranker = Reranker(urls, args.image_root or os.path.realpath(args.manifest_dir), files, yes_id, no_id,
                            args.batch_size)
        for q in range(2):
            await reranker.rerank(session, texts[q], cands[q, :manifest["k"][0]].tolist())

        new = not os.path.exists(raw_path)
        with open(raw_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["K", "query", "latency_ms", "prompt_tokens"])
            for k in manifest["k"]:
                for q in range(len(texts)):
                    if (k, q) in done:
                        continue
                    ms, tokens = await reranker.rerank(session, texts[q], cands[q, :k].tolist())
                    writer.writerow([k, q, f"{ms:.3f}", f"{tokens:.1f}"])
                    f.flush()
                    print(f"K={k} query={q} {ms:.1f} ms", flush=True)

    with open(raw_path) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(args.manifest_dir, "rerank_latency.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["K", "n_queries", "median_ms", "p95_ms", "tokens_per_pair"])
        for k in manifest["k"]:
            lat = np.array([float(r["latency_ms"]) for r in rows if int(r["K"]) == k])
            tokens = np.array([float(r["prompt_tokens"]) for r in rows if int(r["K"]) == k])
            writer.writerow([k, len(lat), f"{np.median(lat):.2f}", f"{np.percentile(lat, 95):.2f}", f"{tokens.mean():.1f}"])
    print(f"Saved {os.path.join(args.manifest_dir, 'rerank_latency.csv')}")


def main():
    parser = argparse.ArgumentParser(description="Reranking latency of the exact top-K candidates per query")
    parser.add_argument("--manifest_dir", required=True, help="prepare.py --out_dir")
    parser.add_argument("--urls", required=True, help="Comma-separated vLLM servers; the K candidates are split over them")
    parser.add_argument("--image_root", default=None, help="Path of --manifest_dir on the servers (default: same path)")
    parser.add_argument("--batch_size", type=int, default=64, help="Requests in flight per server")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
