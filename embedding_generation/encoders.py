import os
import argparse
import importlib.util
import tempfile
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from data_loaders import load_mscoco, load_visualnews, load_wit_base, load_multivent, multivent_read_video_bytes
from utils import write_fbin, save_labels, create_labels, pad_labels, normalize_prefix, MultiVectorWriter, copy_multi_vector_prefix

class ImageDataset(Dataset):

    def __init__(self, image_paths: list):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        return image

class TextDataset(Dataset):

    def __init__(self, texts: list):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx]

def image_collate_fn(batch):
    return batch

def text_collate_fn(batch):
    return batch

class VideoDataset(Dataset):

    def __init__(self, records: list, sampling: dict):
        self.records = records
        self.sampling = sampling

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        from qwen_vl_utils.vision_process import fetch_video
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(multivent_read_video_bytes(self.records[idx]))
            f.flush()
            (video, metadata), _ = fetch_video({"video": f.name, **self.sampling}, image_patch_size=16,
                                               return_video_sample_fps=True, return_video_metadata=True)
        return video.round().clamp(0, 255).to(torch.uint8), metadata

class SigLIPEncoder:

    def __init__(self, model_name: str = "siglip2_vitb_32"):
        import open_clip

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        model_map = {
            "siglip2_vitb_32": ("ViT-B-32-SigLIP2-256", "webli"),
            "siglip2_vitl_16": ("ViT-L-16-SigLIP2-256", "webli"),
        }

        if model_name in model_map:
            arch, pretrained = model_map[model_name]
        else:
            raise ValueError(f"Unknown model: {model_name}")

        print(f"Loading SigLIP2 model: {arch} ({pretrained})")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(arch)

        self.model = self.model.to(self.device)
        self.model.eval()

    def encode_images(self, image_paths: list, batch_size: int = 200, num_workers: int = 4) -> np.ndarray:
        dataset = ImageDataset(image_paths)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=image_collate_fn,
            pin_memory=False,
            prefetch_factor=2 if num_workers > 0 else None
        )

        embeddings = []
        print(f"Encoding {len(image_paths)} images...")

        with torch.no_grad():
            for images in tqdm(dataloader, total=len(dataloader)):
                tensors = []
                for img in images:
                    tensors.append(self.preprocess(img).to(self.device))
                batch = torch.stack(tensors)

                image_features = self.model.encode_image(batch)
                image_features = F.normalize(image_features, p=2, dim=-1)
                embeddings.append(image_features.cpu())

        return torch.cat(embeddings).numpy()

    def encode_texts(self, texts: list, batch_size: int = 512, num_workers: int = 4) -> np.ndarray:
        dataset = TextDataset(texts)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=min(num_workers, 2),
            collate_fn=text_collate_fn,
            pin_memory=False,
            prefetch_factor=2 if num_workers > 0 else None
        )

        embeddings = []
        print(f"Encoding {len(texts)} texts...")

        with torch.no_grad():
            for batch_texts in tqdm(dataloader, total=len(dataloader)):
                tokens = self.tokenizer(batch_texts).to(self.device)

                text_features = self.model.encode_text(tokens)
                text_features = F.normalize(text_features, p=2, dim=-1)
                embeddings.append(text_features.cpu())

        return torch.cat(embeddings).numpy()

class CLIPEncoder:

    def __init__(self, model_name: str = "laion_vitb_32"):
        import open_clip

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        model_map = {
            "laion_vitb_32": ("hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K", None),
            "laion_vitl_14": ("hf-hub:laion/CLIP-ViT-L-14-laion2B-s32B-b82K", None),
            "laion_vitG_14": ("hf-hub:laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", None)
        }

        if model_name in model_map:
            arch, pretrained = model_map[model_name]
        else:
            raise ValueError(f"Unknown model: {model_name}")

        print(f"Loading OpenCLIP model: {arch} ({pretrained})")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(arch)

        self.model = self.model.to(self.device)
        self.model.eval()

    def encode_images(self, image_paths: list, batch_size: int = 200, num_workers: int = 4) -> np.ndarray:
        dataset = ImageDataset(image_paths)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=image_collate_fn,
            pin_memory=False,
            prefetch_factor=2 if num_workers > 0 else None
        )

        embeddings = []
        print(f"Encoding {len(image_paths)} images...")

        with torch.no_grad():
            for images in tqdm(dataloader, total=len(dataloader)):
                tensors = []
                for img in images:
                    tensors.append(self.preprocess(img).to(self.device))
                batch = torch.stack(tensors)

                image_features = self.model.encode_image(batch)
                image_features = F.normalize(image_features, p=2, dim=-1)
                embeddings.append(image_features.cpu())

        return torch.cat(embeddings).numpy()

    def encode_texts(self, texts: list, batch_size: int = 512, num_workers: int = 4) -> np.ndarray:
        dataset = TextDataset(texts)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=min(num_workers, 2),
            collate_fn=text_collate_fn,
            pin_memory=False,
            prefetch_factor=2 if num_workers > 0 else None
        )

        embeddings = []
        print(f"Encoding {len(texts)} texts...")

        with torch.no_grad():
            for batch_texts in tqdm(dataloader, total=len(dataloader)):
                tokens = self.tokenizer(batch_texts).to(self.device)

                text_features = self.model.encode_text(tokens)
                text_features = F.normalize(text_features, p=2, dim=-1)
                embeddings.append(text_features.cpu())

        return torch.cat(embeddings).numpy()

class Qwen3VLEmbeddingEncoder:

    image_batch_size = 32
    text_batch_size = 128

    def __init__(self, model_name: str = "Qwen/Qwen3-VL-Embedding-2B"):
        from huggingface_hub import hf_hub_download

        script = hf_hub_download(model_name, "scripts/qwen3_vl_embedding.py")
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", script)
        self.official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.official)
        print(f"Loading {model_name}")
        self.embedder = self.official.Qwen3VLEmbedder(model_name, dtype=torch.bfloat16)

    def _process(self, items: list) -> np.ndarray:
        return self.embedder.process(items).float().cpu().numpy()

    def encode_images(self, image_paths: list, batch_size: int = 32, num_workers: int = 4) -> np.ndarray:
        dataloader = DataLoader(ImageDataset(image_paths), batch_size=batch_size, num_workers=num_workers,
                                collate_fn=image_collate_fn, prefetch_factor=2 if num_workers > 0 else None)
        print(f"Encoding {len(image_paths)} images...")
        return np.concatenate([self._process([{"image": img} for img in images]) for images in tqdm(dataloader)])

    def encode_texts(self, texts: list, batch_size: int = 128, num_workers: int = 0) -> np.ndarray:
        print(f"Encoding {len(texts)} texts...")
        return np.concatenate([self._process([{"text": t} for t in texts[s:s + batch_size]])
                               for s in tqdm(range(0, len(texts), batch_size))])

    def encode_videos(self, records: list, batch_size: int = 4, num_workers: int = 12) -> np.ndarray:
        e = self.embedder
        sampling = {"fps": self.official.FPS, "max_frames": self.official.MAX_FRAMES,
                    "total_pixels": self.official.MAX_TOTAL_PIXELS}
        dataloader = DataLoader(VideoDataset(records, sampling), batch_size=batch_size,
                                num_workers=num_workers, collate_fn=image_collate_fn,
                                prefetch_factor=2 if num_workers > 0 else None)
        conversation = [{"role": "system", "content": [{"type": "text", "text": e.default_instruction}]},
                        {"role": "user", "content": [{"type": "video", "video": "preloaded"}]}]
        embeddings = []
        print(f"Encoding {len(records)} videos...")
        with torch.no_grad():
            for batch in tqdm(dataloader):
                text = e.processor.apply_chat_template([conversation] * len(batch), add_generation_prompt=True, tokenize=False)
                inputs = e.processor(text=text, videos=[v.float() for v, _ in batch], video_metadata=[m for _, m in batch],
                                     truncation=True, max_length=e.max_length, padding=True, do_resize=False,
                                     do_sample_frames=False, return_tensors="pt")
                inputs = {k: v.to(e.model.device) for k, v in inputs.items()}
                hidden = e.model(**inputs).last_hidden_state
                emb = e._pooling_last(hidden, inputs["attention_mask"])
                embeddings.append(F.normalize(emb.float(), p=2, dim=-1).cpu().numpy())
        return np.concatenate(embeddings)

class ColPaliEncoder:

    multi_vector = True
    image_batch_size = 8
    text_batch_size = 64

    def __init__(self, model_name: str = "vidore/colpali-v1.3-hf"):
        from transformers import ColPaliForRetrieval, ColPaliProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {model_name}")
        self.model = ColPaliForRetrieval.from_pretrained(model_name, dtype=torch.bfloat16).to(self.device).eval()
        self.processor = ColPaliProcessor.from_pretrained(model_name)
        self.processor.query_prefix = "Query: "

    def _embed(self, batch) -> list:
        batch = {k: v.to(self.device) for k, v in batch.items()}
        with torch.no_grad():
            out = self.model(**batch)
        emb = getattr(out, "embeddings", out).float()
        mask = batch["attention_mask"].bool()
        return [e[m].cpu().numpy() for e, m in zip(emb, mask)]

    def encode_images(self, image_paths: list, batch_size: int = 8, num_workers: int = 4):
        dataloader = DataLoader(ImageDataset(image_paths), batch_size=batch_size, num_workers=num_workers,
                                collate_fn=image_collate_fn, prefetch_factor=2 if num_workers > 0 else None)
        print(f"Encoding {len(image_paths)} images...")
        for images in tqdm(dataloader):
            yield from self._embed(self.processor.process_images(images))

    def encode_texts(self, texts: list, batch_size: int = 64, num_workers: int = 0):
        print(f"Encoding {len(texts)} texts...")
        for s in tqdm(range(0, len(texts), batch_size)):
            yield from self._embed(self.processor.process_queries(list(texts[s:s + batch_size])))

class OpsColQwen3Encoder(ColPaliEncoder):

    def __init__(self, model_name: str = "OpenSearch-AI/Ops-Colqwen3-4B", dims: int = 128):
        from transformers import AutoModel, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {model_name} (dims={dims})")
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True, dims=dims,
                                               dtype=torch.bfloat16).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    def _embed(self, batch) -> list:
        batch = {k: v.to(self.device) for k, v in batch.items()}
        if "pixel_values" in batch:
            n_patches = batch["image_grid_thw"].prod(dim=1)
            batch["pixel_values"] = torch.cat([p[:n] for p, n in zip(batch["pixel_values"], n_patches)])
        with torch.no_grad():
            hidden = self.model.qwen3vl(**batch, use_cache=False).last_hidden_state
            emb = self.model.custom_text_proj(hidden)[..., :self.model.dims]
            emb = (emb / emb.norm(dim=-1, keepdim=True)).float()
        mask = batch["attention_mask"].bool()
        return [e[m].cpu().numpy() for e, m in zip(emb, mask)]

MODELS = ["clip_laion_vitb_32", "clip_laion_vitl_14", "clip_laion_vitG_14", "siglip2_vitb_32", "siglip2_vitl_16",
          "qwen3_vl_embedding_2b", "colpali_v1.3", "ops_colqwen3_4b"]

def get_encoder(model_name: str):
    if model_name == "clip_laion_vitb_32":
        return CLIPEncoder(model_name="laion_vitb_32")
    if model_name == "clip_laion_vitl_14":
        return CLIPEncoder(model_name="laion_vitl_14")
    if model_name == "clip_laion_vitG_14":
        return CLIPEncoder(model_name="laion_vitG_14")
    if model_name == "siglip2_vitb_32":
        return SigLIPEncoder(model_name="siglip2_vitb_32")
    if model_name == "siglip2_vitl_16":
        return SigLIPEncoder(model_name="siglip2_vitl_16")
    if model_name == "qwen3_vl_embedding_2b":
        return Qwen3VLEmbeddingEncoder("Qwen/Qwen3-VL-Embedding-2B")
    if model_name == "colpali_v1.3":
        return ColPaliEncoder("vidore/colpali-v1.3-hf")
    if model_name == "ops_colqwen3_4b":
        return OpsColQwen3Encoder("OpenSearch-AI/Ops-Colqwen3-4B")
    raise ValueError(f"Unknown model: {model_name}")

def write_embeddings(output_dir: str, data: dict, queries: dict, labels: dict, mrl_dims: list):
    for out, dim in [(output_dir, None)] + [(f"{output_dir}/dim{d}", d) for d in mrl_dims]:
        for name, emb in data.items():
            write_fbin(f"{out}/data/{name}.fbin", emb if dim is None else normalize_prefix(emb, dim))
        for name, emb in queries.items():
            write_fbin(f"{out}/query/{name}.fbin", emb if dim is None else normalize_prefix(emb, dim))
        for name, label in labels.items():
            np.save(f"{out}/{name}_labels.npy", label)

def load_splits(args):
    if args.dataset == "mscoco":
        train_images, train_texts, train_text_lengths, test_images, test_texts, test_text_lengths = load_mscoco(args.dataset_dir)
        return train_images, train_texts, [], [], test_images, test_texts, test_text_lengths
    if args.dataset == "visualnews":
        (train_images, train_texts, _, val_images, val_texts, _,
         test_images, test_texts, test_text_lengths) = load_visualnews(args.dataset_dir, args.image_dir)
    else:
        wit_languages = [s.strip() for s in args.wit_languages.split(",")] if args.wit_languages else None
        (train_images, train_texts, _, val_images, val_texts, _,
         test_images, test_texts, test_text_lengths) = load_wit_base(
            image_dir=args.image_dir,
            parquet_glob=os.path.join(args.dataset_dir, "**/*.parquet"),
            languages=wit_languages,
            caption_field=args.wit_caption_field,
            test_ratio=args.wit_test_ratio,
        )
    return train_images, train_texts, val_images, val_texts, test_images, test_texts, test_text_lengths

def encode_image_text(args, encoder, ibs, tbs):
    train_images, train_texts, val_images, val_texts, test_images, test_texts, test_text_lengths = load_splits(args)
    wit = args.dataset == "wit"
    multi_vec = getattr(encoder, "multi_vector", False)
    image_parts = [test_images, train_images, val_images]
    texts = list(test_texts) if (wit and multi_vec) else list(test_texts) + list(train_texts) + list(val_texts)
    out = args.output_dir

    if multi_vec:
        save_labels(args.output_dir, test_text_lengths)
        writer = MultiVectorWriter(f"{out}/data/image_mv")
        for part in image_parts:
            if len(part) == 0:
                continue
            for v in encoder.encode_images(part, batch_size=ibs, num_workers=args.num_workers):
                writer.add(v)
        writer.close()
        writer = MultiVectorWriter(f"{out}/query/text_mv" if wit else f"{out}/data/text_mv")
        for v in encoder.encode_texts(texts, batch_size=tbs, num_workers=args.num_workers):
            writer.add(v)
        writer.close()
        if not wit:
            copy_multi_vector_prefix(f"{out}/data/text_mv", f"{out}/query/text_mv", len(test_texts))
            copy_multi_vector_prefix(f"{out}/data/image_mv", f"{out}/query/image_mv", len(test_images))
        return

    img_labels, txt_labels = create_labels(len(test_text_lengths), test_text_lengths)
    i2t_labels = pad_labels(img_labels, k=max(test_text_lengths), pad_idx=-1)
    t2i_labels = pad_labels(txt_labels, k=1, pad_idx=-1)
    images = np.vstack([encoder.encode_images(part, batch_size=ibs, num_workers=args.num_workers)
                        for part in image_parts if len(part) > 0])
    text = encoder.encode_texts(texts, batch_size=tbs, num_workers=args.num_workers)
    data = {"image": images, "text": text}
    queries = {"image": images[:len(test_images)], "text": text[:len(test_texts)]}
    labels = {"t2i": t2i_labels}
    if not wit:
        labels["i2t"] = i2t_labels
    write_embeddings(out, data, queries, labels, args.mrl_dims)

def encode_multivent(args, encoder, tbs):
    videos, queries, qrels = load_multivent(args.dataset_dir)
    row = {r["doc_id"]: i for i, r in enumerate(videos) if r["split"] == "test"}
    positives = [[row[d] for d in qrels.get(qid, [])] for qid, _ in queries]
    labels = pad_labels(positives, k=max(len(p) for p in positives))
    video = encoder.encode_videos(videos, num_workers=args.num_workers)
    text = encoder.encode_texts([q for _, q in queries], batch_size=tbs, num_workers=args.num_workers)
    write_embeddings(args.output_dir, {"video": video}, {"text": text}, {"t2v": labels}, args.mrl_dims)

def main():
    parser = argparse.ArgumentParser(description="Generate embeddings")
    parser.add_argument("--dataset", type=str, default="mscoco",
                       choices=["mscoco", "visualnews", "wit", "multivent"], help="Dataset name")
    parser.add_argument("--dataset_dir", type=str, default="./data",
                       help="Directory to store/load dataset")
    parser.add_argument("--image_dir", type=str, default="./data/image",
                       help="Image directory")
    parser.add_argument("--model", type=str, default="clip_laion_vitb_32", choices=MODELS, help="Model name")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory")
    parser.add_argument("--num_workers", type=int, default=8,
                       help="Number of workers for data loading")
    parser.add_argument("--image_batch_size", type=int, default=None,
                       help="Batch size for image encoding (default: 256, or the encoder's own)")
    parser.add_argument("--text_batch_size", type=int, default=None,
                       help="Batch size for text encoding (default: 512, or the encoder's own)")
    parser.add_argument("--mrl_dims", type=str, default="",
                       help="Comma-separated Matryoshka prefixes written to <output_dir>/dim<d>/, e.g. 1024,512,256,128,64")
    parser.add_argument("--wit_languages", type=str, default="en",
                       help="Comma-separated language codes (e.g. 'en,fr,de')")
    parser.add_argument("--wit_caption_field", type=str,
                       default="caption_reference_description",
                       help="Primary caption field inside wit_features")
    parser.add_argument("--wit_test_ratio", type=float, default=0.005)
    args = parser.parse_args()
    args.mrl_dims = [int(d) for d in args.mrl_dims.split(",") if d]

    encoder = get_encoder(args.model)
    ibs = args.image_batch_size or getattr(encoder, "image_batch_size", 256)
    tbs = args.text_batch_size or getattr(encoder, "text_batch_size", 512)
    if args.dataset == "multivent":
        encode_multivent(args, encoder, tbs)
    else:
        encode_image_text(args, encoder, ibs, tbs)
    print(f"\nDone! Results saved to {args.output_dir}/")

if __name__ == "__main__":
    main()
