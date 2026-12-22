import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "embedding_generation"))
from data_loaders import load_mscoco, load_visualnews, load_wit_base

K_GRID = {
    "mscoco": [10, 28, 40, 57, 80, 100, 114, 166, 868, 1560, 4710],
    "visualnews": [10, 38, 59, 93, 100, 149, 246, 430, 48341],
    "wit": [10, 100, 1032, 1673, 2527, 4193, 8657, 17054],
}
NUM_QUERIES = {"mscoco": 2500, "visualnews": 100, "wit": 100}
EXT = {"JPEG": "jpg", "PNG": "png", "GIF": "gif", "WEBP": "webp", "BMP": "bmp", "TIFF": "tif"}


def load_images_and_queries(args):
    if args.dataset == "mscoco":
        train_images, _, _, test_images, test_texts, _ = load_mscoco(args.dataset_dir)
        val_images = []
    elif args.dataset == "visualnews":
        (train_images, _, _, val_images, _, _,
         test_images, test_texts, _) = load_visualnews(args.dataset_dir, args.image_dir)
    else:
        (train_images, _, _, val_images, _, _, test_images, test_texts, _) = load_wit_base(
            image_dir=args.image_dir,
            parquet_glob=os.path.join(args.dataset_dir, "**/*.parquet"),
            languages=["en"],
        )
    return list(test_images) + list(train_images) + list(val_images), list(test_texts)


def stage(cid, src, image_dir):
    with Image.open(src) as im:
        name = f"{cid}.{EXT.get(im.format, 'jpg')}"
    dst = os.path.join(image_dir, name)
    if not (os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src)):
        shutil.copyfile(src, dst)
    return name


def main():
    parser = argparse.ArgumentParser(description="Sample queries and stage their exact top-K candidate images")
    parser.add_argument("--dataset", required=True, choices=list(K_GRID))
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--image_dir", default=None, help="Image directory (visualnews, wit)")
    parser.add_argument("--knn_path", required=True, help="t2i_all_nns.ibin")
    parser.add_argument("--label_path", required=True, help="t2i_dev_labels.npy")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    images, texts = load_images_and_queries(args)
    labels = np.load(args.label_path)
    pool = list(range(min(len(texts), len(labels))))
    if args.dataset == "mscoco":
        first = {}
        for q in pool:
            first.setdefault(int(labels[q, 0]), q)
        pool = sorted(first.values())
    sample = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))[:NUM_QUERIES[args.dataset]]]

    n, d = np.fromfile(args.knn_path, dtype=np.int32, count=2)
    knn = np.memmap(args.knn_path, dtype=np.uint32, mode="r", offset=8, shape=(int(n), int(d)))
    cands = np.stack([knn[q, :max(K_GRID[args.dataset])] for q in sample]).astype(np.int64)
    unique = np.unique(cands)

    image_dir = os.path.join(args.out_dir, "images")
    os.makedirs(image_dir, exist_ok=True)
    with ThreadPoolExecutor(16) as ex:
        names = list(tqdm(ex.map(lambda c: stage(int(c), images[int(c)], image_dir), unique),
                          total=len(unique), desc="staging"))

    np.save(os.path.join(args.out_dir, "candidates.npy"), cands)
    with open(os.path.join(args.out_dir, "images.tsv"), "w") as f:
        f.writelines(f"{c}\t{name}\n" for c, name in zip(unique, names))
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump({"k": K_GRID[args.dataset], "query_ids": sample, "queries": [texts[q] for q in sample]},
                  f, ensure_ascii=False)
    print(f"{len(sample)} queries, {len(unique)} candidate images -> {args.out_dir}")


if __name__ == "__main__":
    main()
