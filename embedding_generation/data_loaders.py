import os
import json
import collections
from typing import Tuple, List, Dict, Any, Optional
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

def download_and_extract(url: str, save_path: str, extract_dir: str):
    import zipfile
    import tarfile
    import urllib.request

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    os.makedirs(extract_dir, exist_ok=True)

    if not os.path.exists(save_path):
        print(f"Downloading {url}...")
        urllib.request.urlretrieve(url, save_path)

    if save_path.endswith(".zip"):
        print(f"Extracting {save_path}...")
        with zipfile.ZipFile(save_path, "r") as zf:
            zf.extractall(extract_dir)
    elif save_path.endswith((".tar", ".tar.gz", ".tgz")):
        mode = "r:gz" if save_path.endswith((".tar.gz", ".tgz")) else "r"
        print(f"Extracting {save_path}...")
        with tarfile.open(save_path, mode) as tf:
            tf.extractall(extract_dir)
    else:
        raise ValueError(f"Unsupported archive type: {save_path}")

def load_mscoco(data_dir: str = "./data/coco") -> Tuple[List, List, List, List, List, List]:
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        extract_dir = data_dir

        train_url = "http://images.cocodataset.org/zips/train2017.zip"
        val_url = "http://images.cocodataset.org/zips/val2017.zip"
        anno_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

        download_and_extract(train_url, f"{data_dir}/train2017.zip", extract_dir)
        download_and_extract(val_url, f"{data_dir}/val2017.zip", extract_dir)
        download_and_extract(anno_url, f"{data_dir}/annotations_trainval2017.zip", extract_dir)
    else:
        extract_dir = data_dir

    train_anno_path = f"{extract_dir}/annotations/captions_train2017.json"
    val_anno_path = f"{extract_dir}/annotations/captions_val2017.json"

    with open(train_anno_path, 'r') as f:
        train_data = json.load(f)
    with open(val_anno_path, 'r') as f:
        val_data = json.load(f)

    train_img_dir = f"{extract_dir}/images/train2017"
    if not os.path.isdir(train_img_dir):
        train_img_dir = f"{extract_dir}/train2017"
    val_img_dir = f"{extract_dir}/images/val2017"
    if not os.path.isdir(val_img_dir):
        val_img_dir = f"{extract_dir}/val2017"

    train_annotations = collections.defaultdict(list)
    for anno in train_data['annotations']:
        train_annotations[anno['image_id']].append(anno['caption'])

    train_images = []
    train_texts = []
    train_text_lengths = []
    for img in train_data['images']:
        img_path = f"{train_img_dir}/{img['file_name']}"
        if os.path.exists(img_path):
            captions = train_annotations[img['id']]
            if len(captions) > 0:
                train_images.append(img_path)
                train_text_lengths.append(len(captions))
                for caption in captions:
                    train_texts.append(caption)

    val_annotations = collections.defaultdict(list)
    for anno in val_data['annotations']:
        val_annotations[anno['image_id']].append(anno['caption'])

    test_images = []
    test_texts = []
    test_text_lengths = []
    for img in val_data['images']:
        img_path = f"{val_img_dir}/{img['file_name']}"
        if os.path.exists(img_path):
            captions = val_annotations[img['id']]
            if len(captions) > 0:
                test_images.append(img_path)
                test_text_lengths.append(len(captions))
                for caption in captions:
                    test_texts.append(caption)

    print(f"Loaded {len(train_images)} train images ({len(train_texts)} captions), "
          f"{len(test_images)} test images ({len(test_texts)} captions)")

    return train_images, train_texts, train_text_lengths, test_images, test_texts, test_text_lengths

def load_visualnews(
    data_dir: str = "./data/visualnews",
    image_dir: str = "./data/visualnews/images",
) -> Tuple[List, List, List, List, List, List, List, List, List]:

    train_json = os.path.join(data_dir, "train_data.json")
    val_json = os.path.join(data_dir, "val_data.json")
    test_json = os.path.join(data_dir, "test_data.json")

    for p in [train_json, val_json, test_json]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing split file: {p}")

    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"image_dir does not exist: {image_dir}")

    def _join_image_path(root: str, rel: str) -> str:
        rel = str(rel).strip()
        if rel.startswith("/"):
            rel = rel[1:]
        return os.path.normpath(os.path.join(root, rel))

    def _load_split(split_path: str) -> Tuple[List[str], List[str], List[int]]:
        with open(split_path, "r") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"Expected a list in {split_path}, got: {type(data)}")

        imgs: List[str] = []
        txts: List[str] = []
        lens: List[int] = []

        for ann in data:
            if not isinstance(ann, dict):
                continue

            cap = ann.get("caption", None)
            img_rel = ann.get("image_path", None)

            if cap is None or img_rel is None:
                continue

            cap = str(cap).strip()
            if len(cap) == 0:
                continue

            img_abs = _join_image_path(image_dir, img_rel)

            imgs.append(img_abs)
            txts.append(cap)
            lens.append(1)

        if len(imgs) == 0:
            raise RuntimeError(f"No usable samples found in split: {split_path}")

        return imgs, txts, lens

    train_images, train_texts, train_text_lengths = _load_split(train_json)
    val_images, val_texts, val_text_lengths = _load_split(val_json)
    test_images, test_texts, test_text_lengths = _load_split(test_json)

    print(
        f"Loaded VisualNews: "
        f"{len(train_images)} train pairs, {len(val_images)} val pairs, {len(test_images)} test pairs "
        f"(GT 1:1, text_lengths are all 1)"
    )

    return (
        train_images, train_texts, train_text_lengths,
        val_images, val_texts, val_text_lengths,
        test_images, test_texts, test_text_lengths
    )

def _wit_url_to_path(url: str, image_dir: str) -> str:
    import hashlib
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return os.path.join(image_dir, h[:2], h[2:4], h)

def _wit_bucket(url: str) -> float:
    import hashlib
    h = int(hashlib.sha1(url.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 10000) / 10000.0

def _wit_verify_image(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

def _wit_build_index(
    parquet_glob: str,
    image_dir: str,
    caption_field: str,
    fallback_fields: List[str],
    languages: Optional[List[str]],
) -> List[Tuple[str, List[str]]]:
    import glob as _glob
    import pyarrow.parquet as pq

    shards = sorted(_glob.glob(parquet_glob, recursive=True))
    if not shards:
        raise FileNotFoundError(f"No parquet shards matched {parquet_glob}")

    lang_set = set(languages) if languages else None
    print(f"[wit] scanning {len(shards)} parquet shards")

    per_image: List[Tuple[str, List[str]]] = []
    columns = ["image_url", "wit_features"]
    for s_idx, shard in enumerate(shards):
        table = pq.read_table(shard, columns=columns)
        urls = table["image_url"]
        feats = table["wit_features"]
        for i in range(table.num_rows):
            url = urls[i].as_py()
            if not url:
                continue
            path = _wit_url_to_path(url, image_dir)
            if not os.path.exists(path):
                continue
            ft = feats[i].as_py()
            lang_list = ft.get("language") or []
            primary = ft.get(caption_field) or []
            fallbacks = [ft.get(f) or [] for f in fallback_fields]
            caps: List[str] = []
            for j, lang in enumerate(lang_list):
                if lang_set is not None and lang not in lang_set:
                    continue
                c = primary[j] if j < len(primary) else None
                if not (isinstance(c, str) and c.strip()):
                    c = None
                    for fb in fallbacks:
                        v = fb[j] if j < len(fb) else None
                        if isinstance(v, str) and v.strip():
                            c = v
                            break
                if c:
                    caps.append(c.strip())
            per_image.append((url, caps))
        if (s_idx + 1) % 20 == 0 or s_idx == 0:
            print(f"[wit]   shard {s_idx + 1}/{len(shards)}: cum {len(per_image):,} images")

    from concurrent.futures import ProcessPoolExecutor
    paths = [_wit_url_to_path(url, image_dir) for url, _ in per_image]
    n_workers = min(32, os.cpu_count() or 4)
    print(f"[wit] verifying {len(paths):,} images with {n_workers} workers...")
    oks: List[bool] = [False] * len(paths)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, ok in enumerate(ex.map(_wit_verify_image, paths, chunksize=512)):
            oks[idx] = ok
            if (idx + 1) % 500_000 == 0:
                print(f"[wit]   verified {idx + 1:,}/{len(paths):,}")
    n_bad = sum(1 for ok in oks if not ok)
    per_image = [pi for pi, ok in zip(per_image, oks) if ok]
    print(f"[wit] verify done: {len(per_image):,} ok, {n_bad:,} corrupt (excluded)")
    return per_image

def load_wit_base(
    image_dir: str,
    parquet_glob: str,
    languages: Optional[List[str]] = None,
    caption_field: str = "caption_reference_description",
    fallback_fields: Optional[List[str]] = None,
    test_ratio: float = 0.005,
) -> Tuple[List, List, List, List, List, List, List, List, List]:
    import pickle
    import hashlib

    if fallback_fields is None:
        fallback_fields = ["caption_title_and_reference_description"]

    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"image_dir does not exist: {image_dir}")

    key_src = (
        f"v2|{caption_field}|{','.join(fallback_fields)}|"
        f"{','.join(sorted(languages)) if languages else 'ALL'}|{test_ratio}"
    )
    key = hashlib.sha1(key_src.encode()).hexdigest()[:10]
    cache_path = os.path.join(os.path.dirname(image_dir.rstrip("/")), f"wit_base_loader_cache_{key}.pkl")

    if os.path.exists(cache_path):
        print(f"[wit] loading cached index {cache_path}")
        with open(cache_path, "rb") as f:
            per_image = pickle.load(f)
    else:
        per_image = _wit_build_index(
            parquet_glob=parquet_glob,
            image_dir=image_dir,
            caption_field=caption_field,
            fallback_fields=fallback_fields,
            languages=languages,
        )
        print(f"[wit] caching full index -> {cache_path}")
        with open(cache_path, "wb") as f:
            pickle.dump(per_image, f, protocol=4)

    print(f"[wit] images on disk: {len(per_image):,}")

    train_images: List[str] = []
    train_texts: List[str] = []
    train_text_lengths: List[int] = []
    test_images: List[str] = []
    test_texts: List[str] = []
    test_text_lengths: List[int] = []

    for url, caps in per_image:
        path = _wit_url_to_path(url, image_dir)
        b = _wit_bucket(url)
        if b < test_ratio and len(caps) > 0:
            test_images.append(path)
            test_text_lengths.append(len(caps))
            test_texts.extend(caps)
        else:
            train_images.append(path)
            train_text_lengths.append(len(caps))
            train_texts.extend(caps)

    val_images: List[str] = []
    val_texts: List[str] = []
    val_text_lengths: List[int] = []

    print(
        f"Loaded WIT: "
        f"{len(test_images):,} test (query) / {len(train_images):,} non-test (data-only) "
        f"[total data images = {len(test_images) + len(train_images):,}] "
        f"(langs={languages if languages else 'ALL'}, field={caption_field})"
    )

    return (
        train_images, train_texts, train_text_lengths,
        val_images, val_texts, val_text_lengths,
        test_images, test_texts, test_text_lengths,
    )


def _multivent_videos(dataset_dir: str, split: str) -> List[Dict[str, Any]]:
    import glob
    import re
    import tarfile
    tar_paths = sorted(glob.glob(os.path.join(dataset_dir, split, "*.tar")))
    if not tar_paths:
        raise FileNotFoundError(f"no tars under {os.path.join(dataset_dir, split)}")
    pattern = re.compile(r"^(\d{6})/([^/]+)\.mp4$")
    records = []
    for tar_path in tar_paths:
        with tarfile.open(tar_path, "r:") as tf:
            for member in tf:
                match = pattern.match(member.name)
                if match and member.isfile():
                    records.append({"split": split, "doc_id": match.group(2), "tar": tar_path,
                                    "offset": member.offset_data, "size": member.size})
    if split == "test":
        records.sort(key=lambda r: int(r["doc_id"]))
    return records


def multivent_read_video_bytes(record: Dict[str, Any]) -> bytes:
    with open(record["tar"], "rb") as f:
        f.seek(record["offset"])
        return f.read(record["size"])


def load_multivent(dataset_dir: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], Dict[str, List[str]]]:
    import csv

    videos = _multivent_videos(dataset_dir, "test") + _multivent_videos(dataset_dir, "train")

    with open(os.path.join(dataset_dir, "multivent_2_test_queries.csv"), newline="", encoding="utf-8") as f:
        queries = [(row["Query_id"], row["query"].strip()) for row in csv.DictReader(f)]

    in_corpus = {r["doc_id"] for r in videos if r["split"] == "test"}
    qrels = collections.defaultdict(list)
    with open(os.path.join(dataset_dir, "multivent_2_test_judgments.jsonl"), encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if int(j["relevance"]) >= 1 and str(j["doc_id"]) in in_corpus:
                qrels[j["query_id"]].append(str(j["doc_id"]))

    print(f"Loaded MultiVENT: {len(queries):,} test queries, {len(videos):,} test and train videos")
    return videos, queries, dict(qrels)
