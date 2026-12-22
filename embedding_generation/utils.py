import os
import numpy as np

def write_fbin(filename: str, data: np.ndarray):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    
    data = data.astype(np.float32)
    rows, cols = data.shape
    
    with open(filename, 'wb') as f:
        np.array([rows, cols], dtype=np.int32).tofile(f)
        data.tofile(f)
    
    print(f"Saved {filename} with shape {data.shape}")

def pad_labels(neighbors_ll: list, k: int = 100, pad_idx: int = -1) -> np.ndarray:
    n_query = len(neighbors_ll)
    neigh_arr = np.full((n_query, k), pad_idx, dtype=np.int32)
    
    for i, idxs in enumerate(neighbors_ll):
        m = min(k, len(idxs))
        neigh_arr[i, :m] = idxs[:m]
    
    return neigh_arr

def create_labels(n_images: int, text_lengths: list) -> tuple:
    img_labels = []
    txt_labels = []
    
    txt_counter = 0
    for img_idx in range(n_images):
        n_captions = text_lengths[img_idx]
        
        img_labels.append(list(range(txt_counter, txt_counter + n_captions)))
        
        for _ in range(n_captions):
            txt_labels.append([img_idx])
        
        txt_counter += n_captions
    
    return img_labels, txt_labels

def save_labels(output_dir: str, test_text_lengths: list):
    os.makedirs(output_dir, exist_ok=True)
    
    n_test_images = len(test_text_lengths)
    n_test_texts = sum(test_text_lengths)
    
    img_labels, txt_labels = create_labels(n_test_images, test_text_lengths)
    
    max_captions = max(test_text_lengths)
    i2t_labels = pad_labels(img_labels, k=max_captions, pad_idx=-1)
    t2i_labels = pad_labels(txt_labels, k=1, pad_idx=-1)
    
    np.save(f"{output_dir}/i2t_labels.npy", i2t_labels)
    np.save(f"{output_dir}/t2i_labels.npy", t2i_labels)
    
    print(f"Saved labels to {output_dir}/")
    print(f"  I2T: {i2t_labels.shape} ({n_test_images} images -> {n_test_texts} texts)")
    print(f"  T2I: {t2i_labels.shape} ({n_test_texts} texts -> {n_test_images} images)")
    
    return i2t_labels, t2i_labels

def normalize_prefix(data: np.ndarray, dim: int) -> np.ndarray:
    prefix = data[:, :dim]
    return prefix / np.clip(np.linalg.norm(prefix, axis=1, keepdims=True), 1e-12, None)

def write_ibin(filename: str, ids: np.ndarray):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "wb") as f:
        np.array(ids.shape, dtype=np.int32).tofile(f)
        ids.astype(np.uint32).tofile(f)

class MultiVectorWriter:

    def __init__(self, prefix: str):
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        self.prefix = prefix
        self.f = open(prefix + ".f16", "wb")
        self.offsets = [0]

    def add(self, vectors: np.ndarray):
        self.f.write(np.ascontiguousarray(vectors, dtype=np.float16).tobytes())
        self.offsets.append(self.offsets[-1] + len(vectors))

    def close(self):
        self.f.close()
        np.save(self.prefix + "_offsets.npy", np.asarray(self.offsets, dtype=np.int64))
        print(f"Saved {self.prefix}.f16 with {len(self.offsets) - 1} items, {self.offsets[-1]} vectors")

def read_multi_vector(prefix: str):
    offsets = np.load(prefix + "_offsets.npy")
    n_bytes = os.path.getsize(prefix + ".f16")
    dim = n_bytes // (2 * int(offsets[-1]))
    vectors = np.memmap(prefix + ".f16", mode="r", dtype=np.float16, shape=(int(offsets[-1]), dim))
    return vectors, offsets

def copy_multi_vector_prefix(src: str, dst: str, n: int):
    vectors, offsets = read_multi_vector(src)
    writer = MultiVectorWriter(dst)
    step = 1 << 22
    end = int(offsets[n])
    for s in range(0, end, step):
        writer.f.write(np.ascontiguousarray(vectors[s:min(s + step, end)]).tobytes())
    writer.offsets = list(offsets[:n + 1])
    writer.close()
