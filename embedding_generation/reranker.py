import argparse
import json
import os
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from data_loaders import load_mscoco, load_visualnews, load_wit_base

MODEL_NAME = "Qwen/Qwen3-VL-Reranker-8B"
INSTRUCTION = "Retrieve images relevant to the user's query."
QUERY_TEMPLATE = (
    "<instruction>{instruction}</instruction>\n"
    "<query>{query}</query>\n"
    "<document>{document}</document>"
)

DEPTHS_BY_DATASET = {
    "mscoco": sorted(set([1, 5, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000, 3000, 5000,
                          868, 1560, 4710])),
    "visualnews": sorted(set([1, 10, 100, 38, 59, 93, 149, 246, 430, 11269, 48341])),
    "wit": sorted(set([1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000,
                       199, 379, 640, 1032, 1673, 2527, 4193, 8657, 17054])),
}


def _load_pil(item):
    if isinstance(item, str):
        return Image.open(item).convert("RGB")
    if isinstance(item, Image.Image):
        return item
    raise TypeError(f"_load_pil: unexpected image type {type(item).__name__}")


def _slice_images(images, indices):
    return [images[int(c)] for c in indices]


def read_ibin(path):
    with open(path, "rb") as f:
        npts, ndims = np.fromfile(f, dtype=np.int32, count=2)
        ids = np.fromfile(f, dtype=np.uint32, count=int(npts) * int(ndims)).reshape(npts, ndims)
    return ids


def recall_set(pred_top, gt_set):
    if not gt_set:
        return 0.0
    return float(bool((set(pred_top) & set(gt_set)) - {-1}))


def ndcg_at_k(reranked, gt_set, k):
    if not gt_set:
        return 0.0
    top_k = reranked[:k].tolist() if k <= len(reranked) else reranked.tolist()
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in gt_set:
            dcg += 1.0 / np.log2(i + 2)
    n_rel = min(k, len(gt_set))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_rel))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def compute_metrics(knn, gt_sets, scores, depths, n_queries):
    results = {}
    for depth in depths:
        sums = {"recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0,
                "nDCG@5": 0.0, "nDCG@10": 0.0}

        for q_idx in range(n_queries):
            cands = knn[q_idx, :depth]
            reranked = cands[np.argsort(-scores[q_idx, :depth])]

            gt = gt_sets[q_idx]
            sums["recall@1"] += recall_set(reranked[:1].tolist(), gt)
            sums["recall@5"] += recall_set(reranked[:min(5, depth)].tolist(), gt)
            sums["recall@10"] += recall_set(reranked[:min(10, depth)].tolist(), gt)
            sums["nDCG@5"] += ndcg_at_k(reranked, gt, min(5, depth))
            sums["nDCG@10"] += ndcg_at_k(reranked, gt, min(10, depth))

        results[depth] = {k: v / n_queries for k, v in sums.items()}
    return results


def load_reranker(device="cuda"):
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, AutoTokenizer

    print(f"Loading {MODEL_NAME}...")
    lm = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16, trust_remote_code=True
    ).to(device).eval()
    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True, padding_side="left")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    yes_id = tokenizer("yes", add_special_tokens=False)["input_ids"][-1]
    no_id = tokenizer("no", add_special_tokens=False)["input_ids"][-1]
    lm_weight = lm.lm_head.weight.data
    score_weight = (lm_weight[yes_id] - lm_weight[no_id]).unsqueeze(0).to(device)

    return lm.model, processor, score_weight


class BatchDataset(Dataset):

    def __init__(self, candidate_paths, query_text, processor, batch_size):
        self.candidate_paths = candidate_paths
        self.processor = processor
        self.batch_size = batch_size
        self.n_batches = (len(candidate_paths) + batch_size - 1) // batch_size
        self.query_text_formatted = QUERY_TEMPLATE.format(
            instruction=INSTRUCTION,
            query=query_text,
            document="<image>",
        )

    def __len__(self):
        return self.n_batches

    def __getitem__(self, batch_idx):
        from qwen_vl_utils import process_vision_info

        start = batch_idx * self.batch_size
        end = min(start + self.batch_size, len(self.candidate_paths))

        batch_texts = []
        batch_images = []
        for i in range(start, end):
            pil_img = _load_pil(self.candidate_paths[i])
            messages = [
                {"role": "user", "content": [
                    {"type": "text", "text": self.query_text_formatted},
                    {"type": "image", "image": pil_img},
                ]}
            ]
            text_input = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            img_inputs, _ = process_vision_info(messages)
            batch_texts.append(text_input)
            batch_images.extend(img_inputs)
            del pil_img

        inputs = self.processor(
            text=batch_texts, images=batch_images, videos=None,
            return_tensors="pt", padding=True
        )
        return dict(inputs)


def run_reranker(all_image_paths, query_texts, knn, n_queries, max_depth,
                 batch_size, num_workers, device="cuda"):
    inner_model, processor, score_weight = load_reranker(device)

    all_scores = np.full((n_queries, max_depth), -1.0, dtype=np.float32)

    print(f"\nScoring {n_queries} queries x {max_depth} candidates...")
    for q_idx in tqdm(range(n_queries), desc="Scoring"):
        candidates = knn[q_idx, :max_depth]
        candidate_paths = _slice_images(all_image_paths, candidates)

        batch_dataset = BatchDataset(candidate_paths, query_texts[q_idx], processor, batch_size)
        batch_loader = DataLoader(
            batch_dataset, batch_size=None, shuffle=False,
            num_workers=max(1, num_workers), pin_memory=True,
            prefetch_factor=2,
        )

        query_scores = []
        with torch.no_grad():
            for inputs in batch_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                outputs = inner_model(**inputs)
                last_hidden = outputs.last_hidden_state[:, -1, :]
                scores = torch.sigmoid(last_hidden @ score_weight.T).squeeze(-1)
                query_scores.extend(scores.cpu().float().tolist())
                del outputs, last_hidden, scores, inputs

        all_scores[q_idx, :len(query_scores)] = query_scores
        del batch_loader, batch_dataset
        torch.cuda.empty_cache()

    return all_scores


def main():
    parser = argparse.ArgumentParser(description="Rerank exact top-K candidates with Qwen3-VL-Reranker-8B")
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["mscoco", "visualnews", "wit"], help="Dataset name")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Dataset directory (parquet directory for wit)")
    parser.add_argument("--visualnews_image_dir", type=str, default=None,
                        help="(visualnews only) Root of source image subdirectories.")
    parser.add_argument("--wit_image_dir", type=str, default=None,
                        help="(wit only) Root of SHA1-sharded local image files.")
    parser.add_argument("--wit_languages", type=str, default="en",
                        help="(wit only) Comma-separated language codes (e.g. 'en,fr,de').")
    parser.add_argument("--wit_caption_field", type=str,
                        default="caption_reference_description",
                        help="(wit only) Primary caption field inside wit_features.")
    parser.add_argument("--wit_test_ratio", type=float, default=0.005,
                        help="(wit only) Fraction of URL-hash buckets routed to the test split.")
    parser.add_argument("--knn_path", type=str, required=True,
                        help="Path to knn ibin file (text-to-image, embedding order)")
    parser.add_argument("--label_path", type=str, required=True, help="Path to t2i_labels.npy")
    parser.add_argument("--output_path", type=str, required=True, help="Output JSON path")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8,
                        help="DataLoader workers for image loading")
    parser.add_argument("--query_chunk", type=int, default=None,
                        help="Chunk index for parallel execution")
    parser.add_argument("--query_chunk_size", type=int, default=100,
                        help="Number of queries per chunk (default: 100)")
    args = parser.parse_args()

    depths = DEPTHS_BY_DATASET[args.dataset]
    max_depth = max(depths)

    print(f"Loading {args.dataset} dataset...")
    val_images = []
    if args.dataset == "mscoco":
        train_images, _, _, test_images, test_texts, _ = load_mscoco(args.dataset_dir)
    elif args.dataset == "visualnews":
        if args.visualnews_image_dir is None:
            parser.error("--visualnews_image_dir is required when --dataset visualnews")
        (train_images, _, _, val_images, _, _,
         test_images, test_texts, _) = load_visualnews(args.dataset_dir, args.visualnews_image_dir)
    elif args.dataset == "wit":
        if args.wit_image_dir is None:
            parser.error("--wit_image_dir is required when --dataset wit")
        wit_languages = [s.strip() for s in args.wit_languages.split(",")] if args.wit_languages else None
        (train_images, _, _, val_images, _, _,
         test_images, test_texts, _) = load_wit_base(
            image_dir=args.wit_image_dir,
            parquet_glob=os.path.join(args.dataset_dir, "**/*.parquet"),
            languages=wit_languages,
            caption_field=args.wit_caption_field,
            test_ratio=args.wit_test_ratio,
        )

    all_image_paths = test_images + train_images + val_images
    query_texts = test_texts
    n_queries = len(query_texts)

    knn = read_ibin(Path(args.knn_path))
    t2i_labels = np.load(args.label_path)

    aligned_n = min(len(query_texts), knn.shape[0], t2i_labels.shape[0])
    if aligned_n < n_queries:
        print(f"  aligning query count: texts={n_queries}, knn={knn.shape[0]}, "
              f"labels={t2i_labels.shape[0]} -> {aligned_n}")
        query_texts = query_texts[:aligned_n]
        knn = knn[:aligned_n]
        t2i_labels = t2i_labels[:aligned_n]
        n_queries = aligned_n

    max_depth = min(max_depth, knn.shape[1])
    depths = [d for d in depths if d <= max_depth]

    gt_sets = [frozenset(int(x) for x in row if x != -1) for row in t2i_labels]

    seen_images = set()
    selected_indices = []
    for q_idx in range(n_queries):
        img_id = int(t2i_labels[q_idx, 0])
        if img_id >= 0 and img_id not in seen_images:
            seen_images.add(img_id)
            selected_indices.append(q_idx)
    selected_indices = np.array(selected_indices, dtype=np.int64)
    print(f"  first caption per image: {n_queries} queries -> {len(selected_indices)}")

    if args.query_chunk is not None:
        cs = args.query_chunk_size
        base = len(selected_indices)
        start = args.query_chunk * cs
        end = min(start + cs, base)
        assert start < base, \
            f"query_chunk {args.query_chunk} out of range (total {base}, chunk_size {cs})"
        selected_indices = selected_indices[start:end]
        print(f"  --query_chunk {args.query_chunk}: indices [{start}:{end}] "
              f"({len(selected_indices)} queries)")

    query_texts = [query_texts[i] for i in selected_indices]
    knn = knn[selected_indices]
    gt_sets = [gt_sets[i] for i in selected_indices]
    n_queries = len(selected_indices)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_scores = run_reranker(
        all_image_paths, query_texts, knn, n_queries,
        max_depth, args.batch_size, args.num_workers, device
    )

    results = compute_metrics(knn, gt_sets, all_scores, depths, n_queries)
    for d in depths:
        r = results[d]
        print(f"  depth={d}: R@1={r['recall@1']:.4f}, R@5={r['recall@5']:.4f}, "
              f"R@10={r['recall@10']:.4f}, nDCG@5={r['nDCG@5']:.4f}, nDCG@10={r['nDCG@10']:.4f}")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"depths": depths, "reranked": {str(d): v for d, v in results.items()}}, f, indent=2)
    print(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    main()
