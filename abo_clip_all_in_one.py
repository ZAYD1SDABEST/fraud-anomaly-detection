'''
#!/usr/bin/env python3
import os, re, json, math, argparse, random, gzip, io, csv, sys, unicodedata, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Union, Iterable

# --- safer CUDA allocator to reduce fragmentation (can be overridden by SLURM env) ---
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:true")

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torchvision import transforms
from torchvision.models.vision_transformer import vit_b_16

from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# module-global for CLI args (used inside helpers without threading through CFG)
_CLI_ARGS = None

# ----------------------------
# Config
# ----------------------------
@dataclass
class CFG:
    # Paths
    listings_dir: str = ""   # e.g. /home/USER/SeniorProject/abo/listings/metadata
    images_root:  str = ""   # e.g. /home/USER/SeniorProject/abo/images/original
    out_dir:      str = "outputs/run1"
    index_csv:    str = ""   # default constructed under out_dir
    splits_csv:   str = ""   # default constructed under out_dir

    # Data / Indexing
    img_size: int = 224
    max_text_len: int = 128          # works with char n-grams
    num_workers: int = 8
    min_title_words: int = 1
    lowercase: bool = True
    remove_sku_like: bool = False
    dedupe_pairs: bool = False
    categories_subset: str = ""      # comma-separated; empty = all
    english_only: bool = False       # kept False to be multilingual

    # Text model (multilingual char n-gram hashing; no internet)
    text_backbone: str = "char_ngram_hash"
    text_vocab_size: int = 50000     # idx 0 = PAD; tokens in [1..V-1]
    text_dim: int = 512

    # Vision model
    proj_dim: int = 512
    proj_hidden: int = 1024
    temperature_init: float = 0.07
    tau_min: float = 0.05
    tau_max: float = 0.08
    freeze_tau: bool = False         # additionally controlled via tau_freeze_epochs
    tau_freeze_epochs: int = 0       # NEW: freeze τ for first N epochs

    # Train (OOM-safe via accumulation)
    batch_size: int = 16
    accum_steps: int = 8
    epochs: int = 12
    lr_head: float = 1e-4
    lr_backbone: float = 5e-5
    weight_decay: float = 5e-2
    warmup_steps: int = 75            # will auto-scale if warmup_auto=True
    warmup_auto: bool = True          # NEW: set warmup to 10% of total steps
    cosine_decay: bool = True
    amp: bool = True
    seed: int = 42
    ckpt_every: int = 1
    clip_grad: Optional[float] = 1.0
    grad_ckpt: bool = True  # gradient checkpoint ViT encoder blocks
    log_every: int = 50

    # EMA (optional)
    use_ema: bool = False
    ema_decay: float = 0.999

    # LLRD (optional)
    use_llrd: bool = False
    llrd_decay: float = 0.8  # per-layer lr multiplier going deeper -> shallower

    # Eval
    k_list: Tuple[int, ...] = (1, 5, 10)
    limit_eval: int = 0   # 0 = no cap

    # NEW: caps to “start small”
    cap_train: int = 60000     # 0 = no cap
    cap_val:   int = 1000
    cap_test:  int = 1000
    cap_by_item: bool = True  # sample by item_id (recommended)

    # Classification extras
    l2norm_before_cls: bool = True  # NEW: L2-normalize embeddings before classifier
    tta_crops: int = 0              # NEW: 0 disables TTA, else {2,3}
    topk: int = 0                   # NEW: report Top-k if >0 and scores are available

    # Confusion plot options
    cm_top_classes: int = 60  # plot subset with highest test support for readability (set 0 for all)

    # Cropping options for evaluation/inference
    crop_mode: str = "none"   # "none" or "center_zoom"
    crop_scale: float = 0.7   # central fraction of the image to keep (e.g. 0.7 = 70% center box)

# ----------------------------
# Utilities
# ----------------------------
SKU_RE = re.compile(r"\b(ASIN|UPC|EAN|SKU|MPN)[-: ]?\w+\b|[A-Z0-9]{7,}", re.IGNORECASE)
_TITLE_KEY_RE = re.compile(r"(title|name)$", re.IGNORECASE)

def set_seed(s: int):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def unicode_normalize(s: str) -> str:
    # Unicode-safe normalization for multilingual text
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def clean_title(s: str, lowercase=True, remove_sku_like=False) -> Optional[str]:
    if not isinstance(s, str):
        return None
    s = unicode_normalize(s)
    if lowercase:
        s = s.casefold()
    if remove_sku_like:
        s = SKU_RE.sub("", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s or None

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------- Multilingual Char N-gram hashing ----------
def fnv1a_32(b: bytes) -> int:
    h = 0x811C9DC5
    for x in b:
        h ^= x
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

class CharNGramHasher:
    """
    Unicode-safe character n-gram hashing.
    Emits indices in [1..vocab_size-1]; 0 is reserved for PAD.
    """
    def __init__(self, n_min=3, n_max=5, vocab_size=50000, max_len=128):
        self.n_min = n_min
        self.n_max = n_max
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text: str) -> List[int]:
        t = unicode_normalize(text)
        chars = list(t)
        feats: List[int] = []
        L = len(chars)
        for n in range(self.n_min, self.n_max + 1):
            for i in range(0, max(0, L - n + 1)):
                gram = "".join(chars[i:i+n]).encode("utf-8", "ignore")
                idx = fnv1a_32(gram) % (self.vocab_size - 1)
                feats.append(idx + 1)
                if len(feats) >= self.max_len:
                    break
            if len(feats) >= self.max_len:
                break
        if not feats:
            idx = fnv1a_32(t.encode("utf-8", "ignore")) % (self.vocab_size - 1)
            feats = [idx + 1]
        return feats[:self.max_len]

# ----------------------------
# Title extraction
# ----------------------------
def _collect_strings_from_value(v: Union[str, dict, list]) -> List[str]:
    out = []
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        val = v.get("value")
        if isinstance(val, str):
            out.append(val)
        for vv in v.values():
            out.extend(_collect_strings_from_value(vv))
    elif isinstance(v, list):
        for el in v:
            out.extend(_collect_strings_from_value(el))
    return out

def deep_find_title_strings(obj: Union[dict, list]) -> List[str]:
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _TITLE_KEY_RE.search(k):
                found.extend(_collect_strings_from_value(v))
            found.extend(deep_find_title_strings(v))
    elif isinstance(obj, list):
        for el in obj:
            found.extend(deep_find_title_strings(el))
    return found

def _prefer_english(entries: List[dict]) -> Optional[str]:
    if not entries:
        return None
    for pref in ("en_US", "en_GB", "en_AU", "en_CA", "en_IN", "en_AE"):
        for d in entries:
            if isinstance(d, dict) and d.get("language_tag") == pref and isinstance(d.get("value"), str):
                return d["value"]
    for d in entries:
        lt = d.get("language_tag")
        if isinstance(lt, str) and lt.startswith("en_") and isinstance(d.get("value"), str):
            return d["value"]
    for d in entries:
        if isinstance(d, dict) and isinstance(d.get("value"), str):
            return d["value"]
    return None

def choose_best_title(cands: List[str], lowercase=True, remove_sku_like=False) -> Optional[str]:
    cleaned = []
    for s in cands:
        cs = clean_title(s, lowercase=lowercase, remove_sku_like=remove_sku_like)
        if cs:
            cleaned.append(cs)
    if not cleaned:
        return None
    cleaned.sort(key=len, reverse=True)
    return cleaned[0]

def extract_title_from_listing(j: dict, lowercase=True, remove_sku_like=False, english_only=False) -> Optional[str]:
    if isinstance(j.get("item_name"), list) and j["item_name"]:
        v = _prefer_english(j["item_name"]) if english_only else _prefer_english(j["item_name"]) or choose_best_title(_collect_strings_from_value(j["item_name"]), lowercase, remove_sku_like)
        if isinstance(v, str):
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
    if isinstance(j.get("titles"), list) and j["titles"]:
        v = _prefer_english(j["titles"]) if english_only else _prefer_english(j["titles"]) or choose_best_title(_collect_strings_from_value(j["titles"]), lowercase, remove_sku_like)
        if isinstance(v, str):
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
    for k in ("title", "product_title", "name", "item_name", "product_name", "display_name"):
        v = j.get(k)
        if isinstance(v, str) and v.strip():
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
        if isinstance(v, (list, dict)):
            best = choose_best_title(_collect_strings_from_value(v), lowercase, remove_sku_like)
            if best:
                return best
    deep_cands = deep_find_title_strings(j)
    return choose_best_title(deep_cands, lowercase, remove_sku_like)

# ----------------------------
# Index building
# ----------------------------
def load_images_metadata(images_root: Path) -> Dict[str, str]:
    meta_csv = images_root.parent / "metadata" / "images.csv.gz"
    if not meta_csv.exists():
        raise SystemExit(f"[index] Missing images metadata: {meta_csv}")
    df = pd.read_csv(str(meta_csv), compression="gzip")
    abs_paths = (images_root / df["path"]).astype(str)
    df["_abs"] = abs_paths
    df["exists"] = df["_abs"].map(lambda p: Path(p).exists())
    print(f"[index] images.csv rows={len(df)} exists_under_root={int(df['exists'].sum())}")
    return dict(zip(df["image_id"].astype(str), df["_abs"]))

def iter_listing_objects(shard_path: Path) -> Iterable[dict]:
    with gzip.open(shard_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line in ("[", "]", "[,", "],", ","):
                continue
            if line.endswith(","):
                line = line[:-1]
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue

def extract_listing_core(j: dict) -> Tuple[Optional[str], str, Optional[str], List[str]]:
    item_id = j.get("item_id") or j.get("asin") or j.get("listing_id") or j.get("id")
    if isinstance(item_id, (list, dict)):
        item_id = None
    if not isinstance(item_id, str):
        item_id = None

    ptype = ""
    pt_raw = j.get("product_type")
    if isinstance(pt_raw, list) and pt_raw:
        for el in pt_raw:
            if isinstance(el, dict) and isinstance(el.get("value"), str):
                ptype = el["value"]; break
            if isinstance(el, str) and el.strip():
                ptype = el.strip(); break
    elif isinstance(pt_raw, str):
        ptype = pt_raw.strip()

    title = extract_title_from_listing(
        j, lowercase=True, remove_sku_like=False, english_only=False
    )

    image_ids = []
    mid = j.get("main_image_id")
    if isinstance(mid, str) and mid.strip():
        image_ids.append(mid.strip())
    oid = j.get("other_image_id")
    if isinstance(oid, list):
        image_ids.extend([x for x in oid if isinstance(x, str) and x.strip()])

    return item_id, ptype, title, image_ids

def build_index(cfg: CFG):
    listings_dir = Path(os.path.expandvars(cfg.listings_dir)).resolve()
    images_root  = Path(os.path.expandvars(cfg.images_root)).resolve()
    out_dir      = Path(cfg.out_dir); ensure_dir(out_dir)
    out_csv      = Path(cfg.index_csv) if cfg.index_csv else out_dir / "abo_index.csv"

    id2path = load_images_metadata(images_root)
    subset = set([t.strip().lower() for t in cfg.categories_subset.split(",") if t.strip()]) if cfg.categories_subset else set()

    rows = []
    shards = sorted(list(listings_dir.glob("listings_*.json.gz")))
    if not shards:
        raise SystemExit(f"[index] No shards found under {listings_dir} (expected listings_*.json.gz).")

    total_seen = total_with_main = total_matched = 0

    for si, shard in enumerate(shards, 1):
        seen = with_main = matched = 0
        new_rows = 0
        for j in iter_listing_objects(shard):
            item_id, ptype, title, image_ids = extract_listing_core(j)
            if item_id is None or not image_ids:
                continue
            seen += 1
            if image_ids:
                with_main += 1

            if cfg.categories_subset and ptype and ptype.lower() not in subset:
                continue

            if not title:
                continue

            for iid in image_ids:
                p = id2path.get(str(iid))
                if p and Path(p).exists():
                    matched += 1
                    rows.append({
'''
#!/usr/bin/env python3
import os, re, json, math, argparse, random, gzip, io, csv, sys, unicodedata, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Union, Iterable

# --- safer CUDA allocator to reduce fragmentation (can be overridden by SLURM env) ---
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:true")

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torchvision import transforms
from torchvision.models.vision_transformer import vit_b_16

from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# module-global for CLI args (used inside helpers without threading through CFG)
_CLI_ARGS = None

# ----------------------------
# Config
# ----------------------------
@dataclass
class CFG:
    # Paths
    listings_dir: str = ""   # e.g. /home/USER/SeniorProject/abo/listings/metadata
    images_root:  str = ""   # e.g. /home/USER/SeniorProject/abo/images/original
    out_dir:      str = "outputs/run1"
    index_csv:    str = ""   # default constructed under out_dir
    splits_csv:   str = ""   # default constructed under out_dir

    # Data / Indexing
    img_size: int = 224
    max_text_len: int = 128          # works with char n-grams
    num_workers: int = 8
    min_title_words: int = 1
    lowercase: bool = True
    remove_sku_like: bool = False
    dedupe_pairs: bool = False
    categories_subset: str = ""      # comma-separated; empty = all
    english_only: bool = False       # kept False to be multilingual

    # Text model (multilingual char n-gram hashing; no internet)
    text_backbone: str = "char_ngram_hash"
    text_vocab_size: int = 50000     # idx 0 = PAD; tokens in [1..V-1]
    text_dim: int = 512

    # Vision model
    proj_dim: int = 512
    proj_hidden: int = 1024
    temperature_init: float = 0.07
    tau_min: float = 0.05
    tau_max: float = 0.08
    freeze_tau: bool = False         # additionally controlled via tau_freeze_epochs
    tau_freeze_epochs: int = 0       # freeze τ for first N epochs

    # Train (OOM-safe via accumulation)
    batch_size: int = 16
    accum_steps: int = 8
    epochs: int = 12
    lr_head: float = 1e-4
    lr_backbone: float = 5e-5
    weight_decay: float = 5e-2
    warmup_steps: int = 75            # will auto-scale if warmup_auto=True
    warmup_auto: bool = True          # set warmup to 10% of total steps
    cosine_decay: bool = True
    amp: bool = True
    seed: int = 42
    ckpt_every: int = 1
    clip_grad: Optional[float] = 1.0
    grad_ckpt: bool = True  # gradient checkpoint ViT encoder blocks
    log_every: int = 50

    # EMA (optional)
    use_ema: bool = False
    ema_decay: float = 0.999

    # LLRD (optional)
    use_llrd: bool = False
    llrd_decay: float = 0.8  # per-layer lr multiplier going deeper -> shallower

    # Eval
    k_list: Tuple[int, ...] = (1, 5, 10)
    limit_eval: int = 0   # 0 = no cap

    # Caps (default: uncapped; can still be overridden via CLI)
    cap_train: int = 60000     # 0 = no cap
    cap_val:   int = 1000
    cap_test:  int = 1000
    cap_by_item: bool = True  # sample by item_id (recommended)

    # Classification extras
    l2norm_before_cls: bool = True
    tta_crops: int = 0
    topk: int = 0

    # Confusion plot options
    cm_top_classes: int = 60  # plot subset with highest test support for readability (set 0 for all)

    # Cropping options for evaluation/inference
    crop_mode: str = "none"   # "none" or "center_zoom"
    crop_scale: float = 0.7   # central fraction of the image to keep (e.g. 0.7 = 70% center box)

# ----------------------------
# Utilities
# ----------------------------
SKU_RE = re.compile(r"\b(ASIN|UPC|EAN|SKU|MPN)[-: ]?\w+\b|[A-Z0-9]{7,}", re.IGNORECASE)
_TITLE_KEY_RE = re.compile(r"(title|name)$", re.IGNORECASE)

def set_seed(s: int):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def unicode_normalize(s: str) -> str:
    # Unicode-safe normalization for multilingual text
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def clean_title(s: str, lowercase=True, remove_sku_like=False) -> Optional[str]:
    if not isinstance(s, str):
        return None
    s = unicode_normalize(s)
    if lowercase:
        s = s.casefold()
    if remove_sku_like:
        s = SKU_RE.sub("", s)
        s = re.sub(r"\s+", " ", s).strip()
    return s or None

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------- Multilingual Char N-gram hashing ----------
def fnv1a_32(b: bytes) -> int:
    h = 0x811C9DC5
    for x in b:
        h ^= x
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h

class CharNGramHasher:
    """
    Unicode-safe character n-gram hashing.
    Emits indices in [1..vocab_size-1]; 0 is reserved for PAD.
    """
    def __init__(self, n_min=3, n_max=5, vocab_size=50000, max_len=128):
        self.n_min = n_min
        self.n_max = n_max
        self.vocab_size = vocab_size
        self.max_len = max_len

    def encode(self, text: str) -> List[int]:
        t = unicode_normalize(text)
        chars = list(t)
        feats: List[int] = []
        L = len(chars)
        for n in range(self.n_min, self.n_max + 1):
            for i in range(0, max(0, L - n + 1)):
                gram = "".join(chars[i:i+n]).encode("utf-8", "ignore")
                idx = fnv1a_32(gram) % (self.vocab_size - 1)
                feats.append(idx + 1)
                if len(feats) >= self.max_len:
                    break
            if len(feats) >= self.max_len:
                break
        if not feats:
            idx = fnv1a_32(t.encode("utf-8", "ignore")) % (self.vocab_size - 1)
            feats = [idx + 1]
        return feats[:self.max_len]

# ----------------------------
# Title extraction
# ----------------------------
def _collect_strings_from_value(v: Union[str, dict, list]) -> List[str]:
    out = []
    if isinstance(v, str):
        out.append(v)
    elif isinstance(v, dict):
        val = v.get("value")
        if isinstance(val, str):
            out.append(val)
        for vv in v.values():
            out.extend(_collect_strings_from_value(vv))
    elif isinstance(v, list):
        for el in v:
            out.extend(_collect_strings_from_value(el))
    return out

def deep_find_title_strings(obj: Union[dict, list]) -> List[str]:
    found: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _TITLE_KEY_RE.search(k):
                found.extend(_collect_strings_from_value(v))
            found.extend(deep_find_title_strings(v))
    elif isinstance(obj, list):
        for el in obj:
            found.extend(deep_find_title_strings(el))
    return found

def _prefer_english(entries: List[dict]) -> Optional[str]:
    if not entries:
        return None
    for pref in ("en_US", "en_GB", "en_AU", "en_CA", "en_IN", "en_AE"):
        for d in entries:
            if isinstance(d, dict) and d.get("language_tag") == pref and isinstance(d.get("value"), str):
                return d["value"]
    for d in entries:
        lt = d.get("language_tag")
        if isinstance(lt, str) and lt.startswith("en_") and isinstance(d.get("value"), str):
            return d["value"]
    for d in entries:
        if isinstance(d, dict) and isinstance(d.get("value"), str):
            return d["value"]
    return None

def choose_best_title(cands: List[str], lowercase=True, remove_sku_like=False) -> Optional[str]:
    cleaned = []
    for s in cands:
        cs = clean_title(s, lowercase=lowercase, remove_sku_like=remove_sku_like)
        if cs:
            cleaned.append(cs)
    if not cleaned:
        return None
    cleaned.sort(key=len, reverse=True)
    return cleaned[0]

def extract_title_from_listing(j: dict, lowercase=True, remove_sku_like=False, english_only=False) -> Optional[str]:
    if isinstance(j.get("item_name"), list) and j["item_name"]:
        v = _prefer_english(j["item_name"]) if english_only else _prefer_english(j["item_name"]) or choose_best_title(_collect_strings_from_value(j["item_name"]), lowercase, remove_sku_like)
        if isinstance(v, str):
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
    if isinstance(j.get("titles"), list) and j["titles"]:
        v = _prefer_english(j["titles"]) if english_only else _prefer_english(j["titles"]) or choose_best_title(_collect_strings_from_value(j["titles"]), lowercase, remove_sku_like)
        if isinstance(v, str):
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
    for k in ("title", "product_title", "name", "item_name", "product_name", "display_name"):
        v = j.get(k)
        if isinstance(v, str) and v.strip():
            ct = clean_title(v, lowercase=lowercase, remove_sku_like=remove_sku_like)
            if ct:
                return ct
        if isinstance(v, (list, dict)):
            best = choose_best_title(_collect_strings_from_value(v), lowercase, remove_sku_like)
            if best:
                return best
    deep_cands = deep_find_title_strings(j)
    return choose_best_title(deep_cands, lowercase, remove_sku_like)

# ----------------------------
# Index building
# ----------------------------
def load_images_metadata(images_root: Path) -> Dict[str, str]:
    meta_csv = images_root.parent / "metadata" / "images.csv.gz"
    if not meta_csv.exists():
        raise SystemExit(f"[index] Missing images metadata: {meta_csv}")
    df = pd.read_csv(str(meta_csv), compression="gzip")
    abs_paths = (images_root / df["path"]).astype(str)
    df["_abs"] = abs_paths
    df["exists"] = df["_abs"].map(lambda p: Path(p).exists())
    print(f"[index] images.csv rows={len(df)} exists_under_root={int(df['exists'].sum())}")
    return dict(zip(df["image_id"].astype(str), df["_abs"]))

def iter_listing_objects(shard_path: Path) -> Iterable[dict]:
    with gzip.open(shard_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line in ("[", "]", "[,", "],", ","):
                continue
            if line.endswith(","):
                line = line[:-1]
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue

def extract_listing_core(j: dict) -> Tuple[Optional[str], str, Optional[str], List[str]]:
    item_id = j.get("item_id") or j.get("asin") or j.get("listing_id") or j.get("id")
    if isinstance(item_id, (list, dict)):
        item_id = None
    if not isinstance(item_id, str):
        item_id = None

    ptype = ""
    pt_raw = j.get("product_type")
    if isinstance(pt_raw, list) and pt_raw:
        for el in pt_raw:
            if isinstance(el, dict) and isinstance(el.get("value"), str):
                ptype = el["value"]; break
            if isinstance(el, str) and el.strip():
                ptype = el.strip(); break
    elif isinstance(pt_raw, str):
        ptype = pt_raw.strip()

    title = extract_title_from_listing(
        j, lowercase=True, remove_sku_like=False, english_only=False
    )

    image_ids = []
    mid = j.get("main_image_id")
    if isinstance(mid, str) and mid.strip():
        image_ids.append(mid.strip())
    oid = j.get("other_image_id")
    if isinstance(oid, list):
        image_ids.extend([x for x in oid if isinstance(x, str) and x.strip()])

    return item_id, ptype, title, image_ids

def build_index(cfg: CFG):
    listings_dir = Path(os.path.expandvars(cfg.listings_dir)).resolve()
    images_root  = Path(os.path.expandvars(cfg.images_root)).resolve()
    out_dir      = Path(cfg.out_dir); ensure_dir(out_dir)
    out_csv      = Path(cfg.index_csv) if cfg.index_csv else out_dir / "abo_index.csv"

    id2path = load_images_metadata(images_root)
    subset = set([t.strip().lower() for t in cfg.categories_subset.split(",") if t.strip()]) if cfg.categories_subset else set()

    rows = []
    shards = sorted(list(listings_dir.glob("listings_*.json.gz")))
    if not shards:
        raise SystemExit(f"[index] No shards found under {listings_dir} (expected listings_*.json.gz).")

    total_seen = total_with_main = total_matched = 0

    for si, shard in enumerate(shards, 1):
        seen = with_main = matched = 0
        new_rows = 0
        for j in iter_listing_objects(shard):
            item_id, ptype, title, image_ids = extract_listing_core(j)
            if item_id is None or not image_ids:
                continue
            seen += 1
            if image_ids:
                with_main += 1

            if cfg.categories_subset and ptype and ptype.lower() not in subset:
                continue

            if not title:
                continue

            for iid in image_ids:
                p = id2path.get(str(iid))
                if p and Path(p).exists():
                    matched += 1
                    rows.append({
                        "item_id": item_id,
                        "image_path": p,
                        "title": title,
                        "product_type": ptype or ""
                    })
                    new_rows += 1

        total_seen      += seen
        total_with_main += with_main
        total_matched   += matched
        print(f"[index] shard {si}/{len(shards)} {shard.name} -> seen={seen:,} matched={matched:,} rows={new_rows:,}")

    if not rows:
        print("[index] No (image,title) pairs found after robust matching. Double-check listings fields and images.csv.gz.", file=sys.stderr)
        with_main_total = 0
        for shard in shards:
            for j in iter_listing_objects(shard):
                if isinstance(j.get("main_image_id"), str):
                    with_main_total += 1
        print(f"[diag] listings scanned={len(shards)} shards; items_with_main_image_id≈{with_main_total:,}", file=sys.stderr)
        raise SystemExit(1)

    df = pd.DataFrame(rows)
    if cfg.dedupe_pairs:
        df = df.drop_duplicates(subset=["item_id", "image_path", "title"])
    df = df[df["image_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    df.to_csv(out_csv, index=False)
    print(f"[index] wrote {len(df):,} rows → {out_csv}")
    print(f"[index] FINAL SUMMARY: seen={total_seen:,} with_main≈{total_with_main:,} matched≈{total_matched:,} kept_rows={len(df):,}")

# ----------------------------
# Splits (stratify by product_type when possible)
# ----------------------------
def make_splits(cfg: CFG, train=0.8, val=0.1, test=0.1):
    out_csv = Path(cfg.index_csv) if cfg.index_csv else Path(cfg.out_dir) / "abo_index.csv"
    df = pd.read_csv(out_csv)
    if "product_type" not in df.columns:
        df["product_type"] = "unknown"

    items = df[["item_id","product_type"]].drop_duplicates().reset_index(drop=True)
    g = items.groupby("product_type", dropna=False)
    rng = np.random.default_rng(cfg.seed)

    split_map = {}
    for _, sub in g:
        idxs = sub.index.to_numpy()
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(n*train); n_va = int(n*val)
        tr = idxs[:n_tr]
        va = idxs[n_tr:n_tr+n_va]
        te = idxs[n_tr+n_va:]
        split_map.update({items.loc[i,"item_id"]: "train" for i in tr})
        split_map.update({items.loc[i,"item_id"]: "val"   for i in va})
        split_map.update({items.loc[i,"item_id"]: "test"  for i in te})

    df["split"] = df["item_id"].map(split_map)

    # --- Optional caps (default 0 = disabled) ---
    if any([cfg.cap_train, cfg.cap_val, cfg.cap_test]):
        def _cap(df_all: pd.DataFrame, split_name: str, cap_n: Optional[int], by_item: bool = True) -> pd.DataFrame:
            if not cap_n or cap_n <= 0:
                return df_all
            sub = df_all[df_all["split"] == split_name]
            if sub.empty:
                return df_all
            rng = np.random.default_rng(cfg.seed)
            if by_item:
                item_ids = sub["item_id"].drop_duplicates().to_numpy()
                rng.shuffle(item_ids)
                keep_items = set(item_ids[: min(cap_n, len(item_ids))])
                mask = df_all["item_id"].isin(keep_items) & (df_all["split"] == split_name)
            else:
                idx = sub.index.to_numpy()
                rng.shuffle(idx)
                keep_idx = set(idx[: min(cap_n, len(idx))])
                mask = df_all.index.isin(keep_idx)
            drop_mask = (df_all["split"] == split_name) & (~mask)
            df_all = df_all.loc[~drop_mask].reset_index(drop=True)
            return df_all

        df = _cap(df, "train", cfg.cap_train, by_item=cfg.cap_by_item)
        df = _cap(df, "val",   cfg.cap_val,   by_item=cfg.cap_by_item)
        df = _cap(df, "test",  cfg.cap_test,  by_item=cfg.cap_by_item)

    out_splits = Path(cfg.splits_csv) if cfg.splits_csv else Path(cfg.out_dir) / "abo_splits.csv"
    df.to_csv(out_splits, index=False)
    print(f"[splits] wrote {out_splits} (train/val/test by item_id)")

# ----------------------------
# Dataset
# ----------------------------
class ImageTitleDataset(Dataset):
    def __init__(self, csv_path: str, split: str, img_size=224, max_len=128, aug=False, vocab_size=50000):
        df = pd.read_csv(csv_path)
        if "split" not in df.columns:
            raise ValueError("CSV missing 'split' column. Run --make-splits first.")
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No data for split={split}")
        self.df = df
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.hasher = CharNGramHasher(n_min=3, n_max=5, vocab_size=vocab_size, max_len=max_len)

        if aug:
            self.tfm = transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.1,0.1,0.1,0.05),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
            ])
        else:
            self.tfm = transforms.Compose([
                transforms.Resize(256, antialias=True),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
            ])

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["image_path"]).convert("RGB")
        img = self.tfm(img)
        ids_list = self.hasher.encode(str(r["title"]))
        ids = torch.tensor(ids_list, dtype=torch.long)
        return {"pixel_values": img, "input_ids": ids}

def pad_collate(batch, pad_id=0):
    imgs = torch.stack([b["pixel_values"] for b in batch], 0)
    seqs = [b["input_ids"] for b in batch]
    maxL = max(x.numel() for x in seqs)
    padded = torch.full((len(seqs), maxL), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), maxL), dtype=torch.long)
    for i, s in enumerate(seqs):
        L = s.numel()
        padded[i, :L] = s
        attn[i, :L] = 1
    return {"pixel_values": imgs, "input_ids": padded, "attention_mask": attn}

# ----------------------------
# Text encoder (hashing → MLP projection)
# ----------------------------
class HashTextEncoder(nn.Module):
    def __init__(self, vocab_size=50000, emb_dim=512, proj_hidden=1024, out_dim=512):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, proj_hidden), nn.GELU(),
            nn.Linear(proj_hidden, out_dim)
        )
    def forward(self, input_ids, attention_mask):
        emb = self.emb(input_ids)                               # [B, L, D]
        mask = attention_mask.unsqueeze(-1).float()             # [B, L, 1]
        summed = (emb * mask).sum(1)                            # [B, D]
        denom = mask.sum(1).clamp(min=1.0)                      # [B, 1]
        mean = summed / denom
        z = self.mlp(mean)
        return F.normalize(z, dim=-1)

# ----------------------------
# Grad-checkpoint wrapper for ViT encoder layers
# ----------------------------
class CheckpointedSequential(torch.nn.Module):
    def __init__(self, seq: torch.nn.Sequential):
        super().__init__()
        self.layers = torch.nn.ModuleList(list(seq))
    def forward(self, x):
        for block in self.layers:
            x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
        return x

# ----------------------------
# Vision encoder (ViT-B/16, random init to avoid downloads)
# ----------------------------
class VisionEncoder(nn.Module):
    def __init__(self, out_dim=512, proj_hidden=1024, use_grad_ckpt: bool = False):
        super().__init__()
        self.backbone = vit_b_16(weights=None)
        if use_grad_ckpt:
            enc = self.backbone.encoder
            enc.layers = CheckpointedSequential(enc.layers)
        v_dim = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Identity()
        self.proj = nn.Sequential(
            nn.Linear(v_dim, proj_hidden), nn.GELU(),
            nn.Linear(proj_hidden, out_dim)
        )
    def forward(self, pixel_values):
        z = self.backbone(pixel_values)   # [B, v_dim]
        z = self.proj(z)
        return F.normalize(z, dim=-1)

# ----------------------------
# Dual Encoder
# ----------------------------
class DualEncoder(nn.Module):
    def __init__(self, vocab_size=50000, text_dim=512, proj_hidden=1024, proj_dim=512, temperature_init=0.07, grad_ckpt: bool = False, tau_min=0.05, tau_max=0.08, freeze_tau=False):
        super().__init__()
        self.vision = VisionEncoder(out_dim=proj_dim, proj_hidden=proj_hidden, use_grad_ckpt=grad_ckpt)
        self.text   = HashTextEncoder(vocab_size=vocab_size, emb_dim=text_dim, proj_hidden=proj_hidden, out_dim=proj_dim)
        self.log_tau = nn.Parameter(torch.tensor(math.log(temperature_init), dtype=torch.float32))
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        if freeze_tau:
            self.log_tau.requires_grad_(False)

    def get_tau(self):
        tau = self.log_tau.exp()
        return torch.clamp(tau, self.tau_min, self.tau_max)

    def encode_image(self, pixel_values): return self.vision(pixel_values)
    def encode_text(self, input_ids, attention_mask): return self.text(input_ids, attention_mask)
    def forward(self, pixel_values, input_ids, attention_mask):
        return self.encode_image(pixel_values), self.encode_text(input_ids, attention_mask), self.get_tau()

# ----------------------------
# Loss & Retrieval Metrics
# ----------------------------
def info_nce_symmetric(z_img, z_txt, temperature):
    logits = (z_img @ z_txt.t()) / temperature
    targets = torch.arange(z_img.size(0), device=z_img.device)
    loss_i2t = torch.nn.functional.cross_entropy(logits, targets)
    loss_t2i = torch.nn.functional.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_i2t + loss_t2i)

def recall_at_k(sim: np.ndarray, k:int) -> float:
    ranks = np.argsort(-sim, axis=1)
    hits = [(np.where(ranks[i]==i)[0][0] < k) for i in range(sim.shape[0])]
    return float(np.mean(hits))

def median_rank(sim: np.ndarray) -> float:
    ranks = np.argsort(-sim, axis=1)
    pos = [np.where(ranks[i]==i)[0][0] + 1 for i in range(sim.shape[0])]
    return float(np.median(pos))

def ndcg_at_k(sim: np.ndarray, k:int=10) -> float:
    N = sim.shape[0]
    ranks = np.argsort(-sim, axis=1)[:, :k]
    gains = (ranks == np.arange(N)[:, None]).astype(np.float32)
    discounts = 1.0 / np.log2(np.arange(2, k+2))
    dcg = (gains * discounts).sum(axis=1)
    idcg = np.ones(N, dtype=np.float32) * discounts[0]
    ndcg = (dcg / idcg).mean()
    return float(ndcg)

# ----------------------------
# EMA utilities
# ----------------------------
def build_ema(model: nn.Module):
    ema = DualEncoder(
        vocab_size=model.text.emb.num_embeddings,
        text_dim=model.text.emb.embedding_dim,
        proj_hidden=model.text.mlp[0].out_features,
        proj_dim=model.vision.proj[-1].out_features,
        temperature_init=float(model.get_tau().detach().cpu().item()),
        grad_ckpt=False,
        tau_min=model.tau_min,
        tau_max=model.tau_max,
        freeze_tau=not model.log_tau.requires_grad
    )
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema

@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, decay: float):
    for (n_e, p_e), (n_m, p_m) in zip(ema.named_parameters(), model.named_parameters()):
        if p_e.data.dtype != p_m.data.dtype:
            p_e.data = p_e.data.to(p_m.data.dtype)
        p_e.data.mul_(decay).add_(p_m.data, alpha=(1.0 - decay))

# ----------------------------
# Train / Retrieval Eval
# ----------------------------
def cosine_schedule(step, total_steps, warmup):
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * prog))

def _no_wd_param(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ["bias","norm","bn","layernorm","pos_embed","position","log_tau"])

def _layer_id_for_vit(name: str) -> int:
    """
    Assign increasing ids for deeper layers for LLRD.
    Expect names like 'vision.backbone.encoder.layers.X...' etc.
    """
    m = re.search(r"encoder\.layers\.(\d+)", name)
    return int(m.group(1)) if m else -1

def build_param_groups(model: DualEncoder, cfg: CFG):
    head_params = list(model.vision.proj.parameters()) + list(model.text.mlp.parameters())
    head_ids = {id(p) for p in head_params}

    if not cfg.use_llrd:
        decay, nodecay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in head_ids:
                continue
            if _no_wd_param(name):
                nodecay.append(param)
            else:
                decay.append(param)
        groups = []
        if decay:
            groups.append({"params": decay, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay, "init_lr": cfg.lr_backbone})
        if nodecay:
            groups.append({"params": nodecay, "lr": cfg.lr_backbone, "weight_decay": 0.0, "init_lr": cfg.lr_backbone})
        if head_params:
            groups.append({"params": head_params, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay, "init_lr": cfg.lr_head})
        return groups

    # LLRD: assign per-layer lr multipliers
    max_layer = -1
    for n, _ in model.named_parameters():
        lid = _layer_id_for_vit(n)
        if lid > max_layer:
            max_layer = lid
    groups = []
    # backbone layers
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in head_ids:
            continue
        base_lr = cfg.lr_backbone
        lid = _layer_id_for_vit(name)
        if lid >= 0:
            mult = cfg.llrd_decay ** (max_layer - lid)  # deeper layers (higher lid) get higher lr
        else:
            mult = 1.0
        lr = base_lr * mult
        wd = 0.0 if _no_wd_param(name) else cfg.weight_decay
        groups.append({"params": [p], "lr": lr, "weight_decay": wd, "init_lr": lr})
    # head
    if head_params:
        groups.append({"params": head_params, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay, "init_lr": cfg.lr_head})
    return groups

def run_train(cfg: CFG):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision('medium')
    except Exception:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir); ensure_dir(out_dir)
    csv_path = Path(cfg.splits_csv) if cfg.splits_csv else Path(cfg.out_dir) / "abo_splits.csv"

    train_ds = ImageTitleDataset(str(csv_path), "train", cfg.img_size, cfg.max_text_len, aug=True,  vocab_size=cfg.text_vocab_size)
    val_ds   = ImageTitleDataset(str(csv_path), "val",   cfg.img_size, cfg.max_text_len, aug=False, vocab_size=cfg.text_vocab_size)

    # -------- class-balanced sampler (inverse-frequency over product_type) --------
    if "product_type" not in train_ds.df.columns:
        train_ds.df["product_type"] = "unknown"
    labels = train_ds.df["product_type"].fillna("unknown").astype(str)
    counts = labels.value_counts()
    inv_freq = 1.0 / counts
    weights_np = labels.map(inv_freq).to_numpy()
    weights = torch.as_tensor(weights_np, dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    print(f"[train] Using class-balanced sampler over {len(counts)} product_type classes.", flush=True)

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,              # NOTE: no shuffle when sampler is used
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=pad_collate,
        persistent_workers=True,
    )

    val_dl   = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=pad_collate,
        persistent_workers=True,
    )

    model = DualEncoder(vocab_size=cfg.text_vocab_size, text_dim=cfg.text_dim,
                        proj_hidden=cfg.proj_hidden, proj_dim=cfg.proj_dim,
                        temperature_init=cfg.temperature_init, grad_ckpt=cfg.grad_ckpt,
                        tau_min=cfg.tau_min, tau_max=cfg.tau_max, freeze_tau=(cfg.tau_freeze_epochs > 0)).to(device)

    param_groups = build_param_groups(model, cfg)
    _all_ids = [id(p) for g in param_groups for p in g["params"]]
    assert len(_all_ids) == len(set(_all_ids)), "Duplicate parameters across optimizer groups"

    opt = AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(0.1 * total_steps) if cfg.warmup_auto else cfg.warmup_steps

    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)

    # EMA
    ema_model = build_ema(model).to(device) if cfg.use_ema else None

    global_step = 0
    best_r1 = -1.0
    for epoch in range(cfg.epochs):
        # unfreeze tau after freeze window
        if epoch >= cfg.tau_freeze_epochs and not model.log_tau.requires_grad:
            model.log_tau.requires_grad_(True)

        model.train()
        run_loss = 0.0
        opt.zero_grad(set_to_none=True)

        for it, batch in enumerate(train_dl):
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            ids  = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=cfg.amp):
                zi, zt, tau = model(imgs, ids, attn)
                loss = info_nce_symmetric(zi, zt, tau) / max(1, cfg.accum_steps)

            scaler.scale(loss).backward()

            if (it + 1) % cfg.accum_steps == 0:
                if cfg.clip_grad is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)

                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

                global_step += 1
                mult = cosine_schedule(global_step, total_steps, warmup_steps) if cfg.cosine_decay else 1.0
                for pg in opt.param_groups:
                    base = pg.get("init_lr", pg["lr"])
                    pg["lr"] = base * mult

                if ema_model is not None:
                    ema_update(ema_model, model, cfg.ema_decay)

            run_loss += float(loss.item()) * max(1, cfg.accum_steps)
            if (it+1) % cfg.log_every == 0:
                lrs = ", ".join(f"{pg['lr']:.2e}" for pg in opt.param_groups)
                print(f"[E{epoch+1}/{cfg.epochs}] it {it+1}/{len(train_dl)} "
                      f"loss {run_loss/(it+1):.4f} tau {float(tau.item()):.3f} lrs [{lrs}] "
                      f"scaler={scaler.get_scale():.1f}", flush=True)

        # evaluate using EMA if enabled
        eval_model = ema_model if ema_model is not None else model
        r, mr, nd = run_eval(cfg, eval_model, val_dl, device)
        print(f"[VAL] R@1={r[1]:.3f} R@5={r[5]:.3f} R@10={r[10]:.3f} MedR={mr:.1f} NDCG@10={nd:.3f}", flush=True)

        ckpt = {"model": eval_model.state_dict(), "cfg": asdict(cfg), "epoch": epoch+1,
                "metrics": {"R@1": r[1], "R@5": r[5], "R@10": r[10], "MedR": mr, "NDCG@10": nd}}
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, out_dir / f"epoch_{epoch+1}.pt")
        if r[1] > best_r1:
            best_r1 = r[1]
            torch.save(ckpt, out_dir / "best.pt")

def eval_retrieval_split(cfg: CFG, model: 'DualEncoder', split: str, device):
    csv_path = Path(cfg.splits_csv) if cfg.splits_csv else Path(cfg.out_dir) / "abo_splits.csv"
    ds = ImageTitleDataset(str(csv_path), split, cfg.img_size, cfg.max_text_len, aug=False, vocab_size=cfg.text_vocab_size)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                    num_workers=cfg.num_workers, pin_memory=True, drop_last=False,
                    collate_fn=pad_collate, persistent_workers=True)
    return run_eval(cfg, model, dl, device)

def run_eval(cfg: CFG, model: 'DualEncoder', dl: DataLoader, device):
    model.eval()
    with torch.no_grad():
        z_imgs, z_txts = [], []
        for batch in dl:
            imgs = batch["pixel_values"].to(device, non_blocking=True)
            ids  = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            zi = model.encode_image(imgs)
            zt = model.encode_text(ids, attn)
            z_imgs.append(zi.cpu()); z_txts.append(zt.cpu())
        z_imgs = torch.cat(z_imgs, 0).numpy()
        z_txts = torch.cat(z_txts, 0).numpy()

    if cfg.limit_eval > 0:
        z_imgs = z_imgs[:cfg.limit_eval]
        z_txts = z_txts[:cfg.limit_eval]

    sims = z_imgs @ z_txts.T
    r = {k: recall_at_k(sims, k) for k in cfg.k_list}
    mr = median_rank(sims)
    nd = ndcg_at_k(sims, 10)
    return r, mr, nd

# ----------------------------
# Inference & Embedding helpers
# ----------------------------
def _hash_titles_batch(titles: List[str], max_len: int, vocab_size: int):
    hasher = CharNGramHasher(n_min=3, n_max=5, vocab_size=vocab_size, max_len=max_len)
    ids_list = [torch.tensor(hasher.encode(t), dtype=torch.long) for t in titles]
    maxL = max(x.numel() for x in ids_list)
    padded = torch.full((len(ids_list), maxL), 0, dtype=torch.long)
    attn = torch.zeros((len(ids_list), maxL), dtype=torch.long)
    for r, s in enumerate(ids_list):
        L = s.numel()
        padded[r, :L] = s
        attn[r, :L] = 1
    return padded, attn

def _maybe_crop_image_pil(im: Image.Image) -> Image.Image:
    """
    Optional center-zoom crop, controlled by CLI args:
    --crop-mode {none,center_zoom}, --crop-scale float
    """
    global _CLI_ARGS
    if _CLI_ARGS is None:
        return im
    mode = getattr(_CLI_ARGS, "crop_mode", "none")
    scale = getattr(_CLI_ARGS, "crop_scale", 0.7)
    if mode != "center_zoom":
        return im
    try:
        scale = float(scale)
    except Exception:
        scale = 0.7
    scale = max(0.1, min(1.0, scale))
    w, h = im.size
    cw, ch = int(w * scale), int(h * scale)
    if cw <= 0 or ch <= 0:
        return im
    left = (w - cw) // 2
    top = (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))

@torch.no_grad()
def encode_titles_hashing(model: 'DualEncoder', titles: List[str], device, max_len=128, vocab_size=50000, bs=512):
    Z = []
    for i in range(0, len(titles), bs):
        batch = titles[i:i+bs]
        padded, attn = _hash_titles_batch(batch, max_len, vocab_size)
        zt = model.encode_text(padded.to(device), attn.to(device))
        Z.append(zt.cpu())
    return torch.cat(Z, 0).numpy()

@torch.no_grad()
def encode_images_paths(model: 'DualEncoder', paths: List[str], device, img_size=224, bs=128):
    tfm = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    Z = []
    for i in range(0, len(paths), bs):
        ims = []
        for p in paths[i:i+bs]:
            im = Image.open(p).convert("RGB")
            im = _maybe_crop_image_pil(im)
            ims.append(tfm(im))
        ims = torch.stack(ims, 0).to(device)
        zi = model.encode_image(ims)
        Z.append(zi.cpu())
    return torch.cat(Z, 0).numpy()

@torch.no_grad()
def encode_images_paths_tta(model: 'DualEncoder', paths: List[str], device, img_size=224, bs=64, n_crops=3):
    tfms = [
        transforms.Compose([transforms.Resize(256), transforms.CenterCrop(img_size),
                            transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
        transforms.Compose([transforms.Resize(288), transforms.CenterCrop(img_size),
                            transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
        transforms.Compose([transforms.Resize(320), transforms.CenterCrop(img_size),
                            transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    ][:max(0, n_crops)]
    if not tfms:
        return encode_images_paths(model, paths, device, img_size=img_size, bs=bs*2)
    Z = []
    for i in range(0, len(paths), bs):
        chunk = paths[i:i+bs]
        feats = []
        for tfm in tfms:
            ims = torch.stack([
                tfm(_maybe_crop_image_pil(Image.open(p).convert("RGB")))
                for p in chunk
            ], 0).to(device)
            feats.append(model.encode_image(ims))
        Z.append(torch.stack(feats, 0).mean(0).cpu())
    return torch.cat(Z, 0).numpy()

def run_infer(cfg: CFG, ckpt_path: str, mode: str, query: str, topk: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mcfg = ckpt.get("cfg", asdict(cfg))
    model = DualEncoder(
        vocab_size=mcfg.get("text_vocab_size", cfg.text_vocab_size),
        text_dim=mcfg.get("text_dim", cfg.text_dim),
        proj_hidden=mcfg.get("proj_hidden", cfg.proj_hidden),
        proj_dim=mcfg.get("proj_dim", cfg.proj_dim),
        temperature_init=mcfg.get("temperature_init", cfg.temperature_init),
        grad_ckpt=mcfg.get("grad_ckpt", cfg.grad_ckpt),
        tau_min=mcfg.get("tau_min", cfg.tau_min),
        tau_max=mcfg.get("tau_max", cfg.tau_max),
        freeze_tau=mcfg.get("freeze_tau", cfg.freeze_tau),
    )
    model.load_state_dict(ckpt["model"]); model.to(device); model.eval()

    df = pd.read_csv(Path(cfg.index_csv) if cfg.index_csv else Path(cfg.out_dir) / "abo_index.csv")

    if mode == "image2text":
        zq = encode_images_paths(model, [query], device, cfg.img_size)
        titles = df["title"].tolist()
        zg = encode_titles_hashing(model, titles, device, cfg.max_text_len, cfg.text_vocab_size)
        sims = zq @ zg.T
        idx = np.argsort(-sims[0])[:topk]
        for r, i in enumerate(idx, 1):
            print(f"{r}. {titles[i]}  (score={sims[0,i]:.3f})")
    else:
        zq = encode_titles_hashing(model, [query], device, cfg.max_text_len, cfg.text_vocab_size)
        paths = df["image_path"].tolist()
        zg = encode_images_paths(model, paths, device, cfg.img_size)
        sims = zq @ zg.T
        idx = np.argsort(-sims[0])[:topk]
        for r, i in enumerate(idx, 1):
            print(f"{r}. {paths[i]}  (score={sims[0,i]:.3f})")

# ----------------------------
# Classification helpers
# ----------------------------
def topk_from_scores(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if k <= 0: return np.nan
    part = np.argpartition(-scores, kth=min(k, scores.shape[1]-1), axis=1)[:, :k]
    row = np.arange(scores.shape[0])[:, None]
    topk = part[row, np.argsort(-scores[row, part], axis=1)]
    return float((topk == y_true[:, None]).any(axis=1).mean())

def cosine_head_fit_predict(Ztr, y_tr, Zte, temperature: float = 0.07):
    Ztr_n = Ztr / (np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-12)
    Zte_n = Zte / (np.linalg.norm(Zte, axis=1, keepdims=True) + 1e-12)
    classes = np.unique(y_tr)
    C = len(classes)
    dim = Ztr.shape[1]
    protos = np.zeros((C, dim), dtype=np.float32)
    for ci, c in enumerate(classes):
        m = Ztr_n[y_tr == c]
        if len(m) == 0:
            continue
        proto = m.mean(axis=0)
        n = np.linalg.norm(proto) + 1e-12
        protos[ci] = proto / n
    scores = Zte_n @ protos.T
    logits = scores / max(temperature, 1e-6)
    y_pred = logits.argmax(axis=1)
    return y_pred, logits

def maybe_cache_embeddings(path: Path, Z: np.ndarray):
    np.save(path, Z)

def load_or_encode_images(model, df, device, img_size, bs, cache_path: Path, tta_crops: int = 0):
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except Exception:
            pass
    paths = df["image_path"].tolist()
    if tta_crops and tta_crops > 0:
        Z = encode_images_paths_tta(model, paths, device, img_size=img_size, bs=max(32, bs//2), n_crops=tta_crops)
    else:
        Z = encode_images_paths(model, paths, device, img_size=img_size, bs=bs)
    maybe_cache_embeddings(cache_path, Z)
    return Z

def load_or_encode_texts(model, df, device, max_len, vocab_size, cache_path: Path):
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except Exception:
            pass
    titles = df["title"].tolist()
    Z = encode_titles_hashing(model, titles, device, max_len, vocab_size)
    maybe_cache_embeddings(cache_path, Z)
    return Z

def temperature_scale_fit(scores_val: np.ndarray, y_val: np.ndarray, init_T: float = 1.0, iters: int = 100, lr: float = 0.01) -> float:
    T = float(init_T)
    for _ in range(iters):
        ex = np.exp(scores_val / max(T, 1e-6))
        proba = ex / (ex.sum(1, keepdims=True) + 1e-12)
        nll = -np.log(proba[np.arange(len(y_val)), y_val] + 1e-12).mean()
        # finite diff grad
        eps = 1e-4
        ex_eps = np.exp(scores_val / max(T+eps, 1e-6))
        proba_eps = ex_eps / (ex_eps.sum(1, keepdims=True) + 1e-12)
        nll_eps = -np.log(proba_eps[np.arange(len(y_val)), y_val] + 1e-12).mean()
        grad = (nll_eps - nll) / eps
        T = float(np.clip(T - lr * grad, 0.05, 5.0))
    return T

# ----------------------------
# SMOTE-style synthesis on embedding space (NEW)
# ----------------------------
def smote_embeddings(
    Z: np.ndarray,
    y: np.ndarray,
    target_per_class: Optional[int] = None,
    per_real: float = 0.0,
    k: int = 5,
    lam_low: float = 0.2,
    lam_high: float = 0.8,
    noise_std: float = 0.0,
    max_mult: float = 3.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic samples within each class by linear interpolation between
    a sample and one of its same-class neighbors in embedding space:
        z_syn = z_i + lambda * (z_j - z_i) + eps,  lambda ~ U[lam_low, lam_high]
    Args:
      Z, y : embeddings and integer labels (same length)
      target_per_class : if set, upsample each class to at least this many samples
      per_real : if >0, create roughly per_real synthetic per real (e.g., 0.5 = +50%)
      k : neighbors per class to choose j from
      lam_low/lam_high : interpolation range
      noise_std : optional small Gaussian jitter
      max_mult : safety cap: don't let a class exceed (1 + max_mult) * original count
    """
    assert Z.shape[0] == len(y)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int64)

    Z_out = [Z]
    y_out = [y]

    classes = np.unique(y)
    for c in classes:
        idx = np.where(y == c)[0]
        n0 = len(idx)
        if n0 < 2:  # cannot SMOTE a singleton
            continue

        # how many to make?
        n_make = 0
        if target_per_class is not None and n0 < target_per_class:
            n_make = target_per_class - n0
        if per_real and per_real > 0:
            n_make = max(n_make, int(math.ceil(per_real * n0)))
        # cap
        n_make = min(n_make, int((1.0 + max_mult) * n0) - n0)
        if n_make <= 0:
            continue

        Zc = Z[idx]
        # class-local neighbors via cosine similarity (Z expected L2-normalized)
        sim = Zc @ Zc.T  # [n0, n0]
        np.fill_diagonal(sim, -np.inf)
        nn_idx = np.argsort(-sim, axis=1)[:, :max(1, k)]
        syn = []
        for _ in range(n_make):
            i = int(rng.integers(0, n0))
            j = int(nn_idx[i, int(rng.integers(0, nn_idx.shape[1]))])
            lam = float(rng.uniform(lam_low, lam_high))
            z = Zc[i] + lam * (Zc[j] - Zc[i])
            if noise_std > 0:
                z = z + rng.normal(0.0, noise_std, size=z.shape)
            # renormalize to stay on the hypersphere (classifier expects this)
            z = z / (np.linalg.norm(z, ord=2) + 1e-12)
            syn.append(z)
        Z_out.append(np.stack(syn, 0))
        y_out.append(np.full(n_make, c, dtype=np.int64))

    Z_syn = np.concatenate(Z_out, 0)
    y_syn = np.concatenate(y_out, 0)
    return Z_syn, y_syn

# ----------------------------
# Classification Eval (TEST)
# ----------------------------
def load_split_df(csv_path: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "split" not in df.columns:
        raise ValueError("CSV missing 'split' column. Run --make-splits first.")
    df = df[df["split"] == split].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows in split={split}")
    if "product_type" not in df.columns:
        df["product_type"] = "unknown"
    df["product_type"] = df["product_type"].fillna("unknown").astype(str)
    return df

@torch.no_grad()
def encode_df_images(model: DualEncoder, df: pd.DataFrame, device, img_size=224, bs=128) -> np.ndarray:
    tfm = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    Z = []
    for i in range(0, len(df), bs):
        batch_paths = df["image_path"].iloc[i:i+bs].tolist()
        ims = []
        for p in batch_paths:
            im = Image.open(p).convert("RGB")
            im = _maybe_crop_image_pil(im)
            ims.append(tfm(im))
        ims = torch.stack(ims, 0).to(device)
        zi = model.encode_image(ims)
        Z.append(zi.cpu())
    return torch.cat(Z, 0).numpy()

@torch.no_grad()
def encode_df_titles(model: DualEncoder, df: pd.DataFrame, device, max_len=128, vocab_size=50000, bs=512) -> np.ndarray:
    titles = df["title"].tolist()
    Z = []
    for i in range(0, len(titles), bs):
        chunk = titles[i:i+bs]
        padded, attn = _hash_titles_batch(chunk, max_len, vocab_size)
        zt = model.encode_text(padded.to(device), attn.to(device))
        Z.append(zt.cpu())
    return torch.cat(Z, 0).numpy()

def _plot_confusion_png(cm_norm: np.ndarray, class_names: List[str], out_path: Path, title: str):
    fig_w = max(8, min(24, 0.22 * len(class_names)))  # adaptive size
    fig_h = fig_w
    plt.figure(figsize=(fig_w, fig_h), dpi=180)
    ax = plt.gca()
    im = ax.imshow(cm_norm, interpolation="nearest")
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_idx = np.arange(len(class_names))
    ax.set_xticks(tick_idx)
    ax.set_yticks(tick_idx)
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def eval_classification(cfg: CFG, ckpt_path: str, backbone: str = "image", cls_model: str = "logreg", knn_k: int = 5, use_cache: bool = True, min_train_support_env: Optional[int] = None, temp_scale: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mcfg = ckpt.get("cfg", asdict(cfg))

    model = DualEncoder(
        vocab_size=mcfg.get("text_vocab_size", cfg.text_vocab_size),
        text_dim=mcfg.get("text_dim", cfg.text_dim),
        proj_hidden=mcfg.get("proj_hidden", cfg.proj_hidden),
        proj_dim=mcfg.get("proj_dim", cfg.proj_dim),
        temperature_init=mcfg.get("temperature_init", cfg.temperature_init),
        grad_ckpt=mcfg.get("grad_ckpt", cfg.grad_ckpt),
        tau_min=mcfg.get("tau_min", cfg.tau_min),
        tau_max=mcfg.get("tau_max", cfg.tau_max),
        freeze_tau=mcfg.get("freeze_tau", cfg.freeze_tau),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    out_dir = Path(cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg.splits_csv) if cfg.splits_csv else Path(cfg.out_dir) / "abo_splits.csv"
    df_tr = load_split_df(str(csv_path), "train")
    df_te = load_split_df(str(csv_path), "test")

    y_tr_labels = df_tr["product_type"].values
    y_te_labels = df_te["product_type"].values
    classes = np.unique(np.concatenate([y_tr_labels, y_te_labels]))
    cls2idx = {c:i for i,c in enumerate(classes)}
    idx2cls = {i:c for c,i in cls2idx.items()}
    y_tr = np.array([cls2idx[c] for c in y_tr_labels], dtype=np.int64)
    y_te = np.array([cls2idx[c] for c in y_te_labels], dtype=np.int64)

    # ----- Encode embeddings (with cache & TTA) -----
    cache_prefix = out_dir
    if backbone == "image":
        if use_cache:
            Ztr = load_or_encode_images(model, df_tr, device, cfg.img_size, bs=cfg.batch_size, cache_path=cache_prefix / f"Ztr_image.npy", tta_crops=cfg.tta_crops)
            Zte = load_or_encode_images(model, df_te, device, cfg.img_size, bs=cfg.batch_size, cache_path=cache_prefix / f"Zte_image.npy", tta_crops=cfg.tta_crops)
        else:
            Ztr = encode_df_images(model, df_tr, device, img_size=cfg.img_size)
            Zte = encode_df_images(model, df_te, device, img_size=cfg.img_size)
    else:
        if use_cache:
            Ztr = load_or_encode_texts(model, df_tr, device, cfg.max_text_len, cfg.text_vocab_size, cache_path=cache_prefix / f"Ztr_text.npy")
            Zte = load_or_encode_texts(model, df_te, device, cfg.max_text_len, cfg.text_vocab_size, cache_path=cache_prefix / f"Zte_text.npy")
        else:
            Ztr = encode_df_titles(model, df_tr, device, max_len=cfg.max_text_len, vocab_size=cfg.text_vocab_size)
            Zte = encode_df_titles(model, df_te, device, max_len=cfg.max_text_len, vocab_size=cfg.text_vocab_size)

    # L2 normalization before classifier
    if cfg.l2norm_before_cls:
        Ztr = Ztr / (np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-12)
        Zte = Zte / (np.linalg.norm(Zte, axis=1, keepdims=True) + 1e-12)

    # ----- Optional SMOTE in embedding space (train only) -----
    global _CLI_ARGS
    if _CLI_ARGS is not None and getattr(_CLI_ARGS, "smote", False):
        print("[smote] before:", {int(c): int((y_tr == c).sum()) for c in np.unique(y_tr)})
        target = _CLI_ARGS.smote_target if getattr(_CLI_ARGS, "smote_target", 0) and _CLI_ARGS.smote_target > 0 else None
        Ztr, y_tr = smote_embeddings(
            Ztr, y_tr,
            target_per_class=target,
            per_real=getattr(_CLI_ARGS, "smote_per_real", 0.0),
            k=getattr(_CLI_ARGS, "smote_k", 5),
            lam_low=getattr(_CLI_ARGS, "smote_lam_low", 0.2),
            lam_high=getattr(_CLI_ARGS, "smote_lam_high", 0.8),
            noise_std=getattr(_CLI_ARGS, "smote_noise", 0.0),
            max_mult=getattr(_CLI_ARGS, "smote_max_mult", 3.0),
            seed=cfg.seed,
        )
        print("[smote] after :", {int(c): int((y_tr == c).sum()) for c in np.unique(y_tr)})

    # ----- Class support table (train/test) ---
    tr_sup = pd.Series(y_tr).value_counts().rename("train_support")
    te_sup = pd.Series(y_te).value_counts().rename("test_support")
    sup = pd.concat([tr_sup, te_sup], axis=1).fillna(0).astype(int)
    sup["class_name"] = sup.index.map(idx2cls)
    sup = sup[["class_name","train_support","test_support"]].sort_values("train_support")
    sup.to_csv(out_dir / "class_support_train_test.csv", index=False)
    print(f"[support] saved train/test support to: {out_dir/'class_support_train_test.csv'}")

    # Optional: filter out ultra-rare classes by train support (env var)
    MIN_TR = int(os.environ.get("MIN_TRAIN_SUPPORT", str(min_train_support_env or 0)))
    if MIN_TR > 0:
        keep_ids = sup.index[sup["train_support"] >= MIN_TR].tolist()
        keep_mask_tr = np.isin(y_tr, keep_ids)
        keep_mask_te = np.isin(y_te, keep_ids)
        Ztr, y_tr = Ztr[keep_mask_tr], y_tr[keep_mask_tr]
        Zte, y_te = Zte[keep_mask_te], y_te[keep_mask_te]
        # also filter df_te so rows stay aligned for downstream analysis
        df_te = df_te.iloc[keep_mask_te].reset_index(drop=True)
        kept = np.unique(np.concatenate([y_tr, y_te]))
        classes = np.array([idx2cls[i] for i in kept])
        remap = {old:i for i, old in enumerate(kept)}
        y_tr = np.array([remap[i] for i in y_tr], dtype=np.int64)
        y_te = np.array([remap[i] for i in y_te], dtype=np.int64)
        idx2cls = {i:c for i,c in enumerate(classes)}

    # ----- Classifier options -----
    topk_val = int(cfg.topk) if cfg.topk else 0
    topk_acc = np.nan
    scores_for_topk = None

    if cls_model == "logreg":
        scaler = StandardScaler(with_mean=True, with_std=True)
        Ztr_s = scaler.fit_transform(Ztr)
        Zte_s = scaler.transform(Zte)
        clf = LogisticRegression(
            max_iter=20,
            n_jobs=-1,
            verbose=0,
            multi_class="multinomial",
            class_weight=None,
            solver="saga",
            tol=1e-3
        )
        clf.fit(Ztr_s, y_tr)
        y_pr = clf.predict(Zte_s)
        try:
            scores_for_topk = clf.predict_proba(Zte_s)
        except Exception:
            scores_for_topk = None
        try:
            conf = scores_for_topk.max(axis=1) if scores_for_topk is not None else np.full(len(y_pr), np.nan)
        except Exception:
            conf = np.full(len(y_pr), np.nan)

    elif cls_model == "svm":
        from sklearn.svm import LinearSVC
        scaler = StandardScaler(with_mean=True, with_std=True)
        Ztr_s = scaler.fit_transform(Ztr)
        Zte_s = scaler.transform(Zte)
        svm = LinearSVC(C=1.0, class_weight="balanced")
        svm.fit(Ztr_s, y_tr)
        y_pr = svm.predict(Zte_s)
        try:
            df_scores = svm.decision_function(Zte_s)
            if df_scores.ndim == 1:
                df_scores = np.stack([-df_scores, df_scores], axis=1)
            scores_for_topk = df_scores
        except Exception:
            scores_for_topk = None
        conf = np.full(len(y_pr), np.nan)

    elif cls_model == "knn":
        knn = KNeighborsClassifier(n_neighbors=knn_k, metric="cosine")
        knn.fit(Ztr, y_tr)
        y_pr = knn.predict(Zte)
        try:
            scores_for_topk = knn.predict_proba(Zte)
        except Exception:
            scores_for_topk = None
        conf = np.full(len(y_pr), np.nan)

    elif cls_model == "cosine":
        y_pr, logits = cosine_head_fit_predict(Ztr, y_tr, Zte, temperature=float(os.environ.get("COS_TEMP", "0.07")))
        scores_for_topk = logits
        conf = np.max(logits, axis=1)

    else:
        raise ValueError(f"Unknown cls_model: {cls_model}")

    # Optional temperature scaling (if scores available)
    if temp_scale and scores_for_topk is not None:
        n_val = max(32, int(0.1 * len(Ztr)))
        if n_val < len(Ztr):
            rng = np.random.default_rng(cfg.seed)
            idx = rng.permutation(len(Ztr))[:n_val]
            if cls_model == "logreg":
                try:
                    scores_val = clf.decision_function(Ztr_s[idx])
                except Exception:
                    scores_val = clf.predict_proba(Ztr_s[idx])
            elif cls_model == "svm":
                scores_val = svm.decision_function(Ztr_s[idx])
                if scores_val.ndim == 1:
                    scores_val = np.stack([-scores_val, scores_val], axis=1)
            elif cls_model == "cosine":
                _, scores_val = cosine_head_fit_predict(Ztr, y_tr, Ztr[idx], temperature=1.0)
            elif cls_model == "knn":
                try:
                    scores_val = knn.predict_proba(Ztr[idx])
                except Exception:
                    scores_val = None
            else:
                scores_val = None
            if scores_val is not None:
                T = temperature_scale_fit(scores_val, y_tr[idx], init_T=1.0, iters=100, lr=0.01)
                scores_for_topk = scores_for_topk / max(T, 1e-6)

    # ----- Metrics -----
    acc = accuracy_score(y_te, y_pr)
    p_micro, r_micro, f_micro, _ = precision_recall_fscore_support(y_te, y_pr, average="micro", zero_division=0)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_te, y_pr, average="macro", zero_division=0)
    if topk_val > 0 and scores_for_topk is not None:
        topk_acc = topk_from_scores(y_te, scores_for_topk, topk_val)

    print("=== Classification (product_type) [TEST] ===")
    print(f"Backbone     : {backbone}")
    more = f" (k={knn_k})" if cls_model=="knn" else ""
    print(f"Classifier   : {cls_model}{more}")
    print(f"Classes      : {len(classes)}")
    print(f"Test samples : {len(y_te)}")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision μ  : {p_micro:.4f}   Recall μ : {r_micro:.4f}   F1 μ : {f_micro:.4f}")
    print(f"Precision M  : {p_macro:.4f}   Recall M : {r_macro:.4f}   F1 M : {f_macro:.4f}")
    if not np.isnan(topk_acc):
        print(f"Top-{topk_val} Acc  : {topk_acc:.4f}")

    # ----- Samples: matches & mismatches -----
    te_rows = df_te.reset_index(drop=True)
    df_samples = pd.DataFrame({
        "image_path": te_rows["image_path"].iloc[:len(y_pr)],
        "title": te_rows["title"].iloc[:len(y_pr)],
        "true_idx": y_te,
        "pred_idx": y_pr,
        "true_label": [idx2cls[i] for i in y_te],
        "pred_label": [idx2cls[i] for i in y_pr],
        "correct": (y_te == y_pr),
        "confidence": conf if conf is not None else np.full(len(y_pr), np.nan)
    })

    df_samples[df_samples["correct"]].to_csv(out_dir / "matches.csv", index=False)
    df_samples[~df_samples["correct"]].to_csv(out_dir / "mismatches.csv", index=False)

    print("\n--- Sample correct predictions (top 10) ---")
    print(df_samples[df_samples["correct"]].head(10)[["true_label","pred_label","confidence","title"]].to_string(index=False))
    print("\n--- Sample misclassifications (top 10) ---")
    print(df_samples[~df_samples["correct"]].head(10)[["true_label","pred_label","confidence","title"]].to_string(index=False))

    # === Image–title similarity + match classification block (NEW) ===
    avg_sim_correct = None
    avg_sim_incorrect = None
    try:
        # Encode image and text embeddings for the same (filtered) df_te
        print("\n[similarity] Encoding image embeddings for test split...", flush=True)
        Z_img_sim = encode_df_images(model, df_te.reset_index(drop=True), device, img_size=cfg.img_size)
        print("[similarity] Encoding text embeddings for test split...", flush=True)
        Z_txt_sim = encode_df_titles(model, df_te.reset_index(drop=True), device,
                                     max_len=cfg.max_text_len, vocab_size=cfg.text_vocab_size)

        # Ensure lengths match df_samples (in case of any small truncations)
        n = min(len(df_samples), Z_img_sim.shape[0], Z_txt_sim.shape[0])
        Z_img_sim = Z_img_sim[:n]
        Z_txt_sim = Z_txt_sim[:n]
        df_samples = df_samples.iloc[:n].copy()

        # Cosine similarity (embeddings from model.encode_* are already L2-normalized)
        sims = (Z_img_sim * Z_txt_sim).sum(axis=1)
        df_samples["img_text_sim"] = sims

        avg_sim_correct = float(df_samples.loc[df_samples["correct"], "img_text_sim"].mean())
        avg_sim_incorrect = float(df_samples.loc[~df_samples["correct"], "img_text_sim"].mean())

        print(f"\n[similarity] Average image–title cosine similarity (correctly classified): {avg_sim_correct:.4f}")
        print(f"[similarity] Average image–title cosine similarity (misclassified):        {avg_sim_incorrect:.4f}")

        # ----- Image–text match classification using similarity threshold -----
        # MATCH_THRESH env var controls the threshold; default is 0.20
        match_thresh = float(os.environ.get("MATCH_THRESH", "0.20"))
        df_samples["match_score"] = df_samples["img_text_sim"]
        df_samples["match_pred"] = df_samples["img_text_sim"] >= match_thresh

        # For now, use "correct" (product_type correct) as a proxy label to inspect behavior
        df_samples["match_true"] = df_samples["correct"]
        match_acc = float((df_samples["match_pred"] == df_samples["match_true"]).mean())
        print(f"[match] Using threshold {match_thresh:.3f}, match accuracy vs classifier correctness = {match_acc:.4f}")

        out_sim_csv = out_dir / "test_predictions_with_similarity.csv"
        df_samples.to_csv(out_sim_csv, index=False)
        print(f"[similarity] Saved test predictions with image–title similarity + match columns to: {out_sim_csv}")

        # Save refined checkpoint if running logreg + SMOTE
        if (_CLI_ARGS is not None and getattr(_CLI_ARGS, "smote", False)
                and cls_model == "logreg"):
            refined = {
                "avg_img_text_sim_correct": avg_sim_correct,
                "avg_img_text_sim_incorrect": avg_sim_incorrect,
                "threshold": match_thresh,
                "origin_ckpt": os.path.basename(ckpt_path),
                "cfg": ckpt.get("cfg", asdict(cfg)),
                "cls_backbone": backbone,
                "cls_model": cls_model,
                "smote_args": {
                    "smote_target": getattr(_CLI_ARGS, "smote_target", 0),
                    "smote_per_real": getattr(_CLI_ARGS, "smote_per_real", 0.0),
                    "smote_k": getattr(_CLI_ARGS, "smote_k", 5),
                    "smote_lam_low": getattr(_CLI_ARGS, "smote_lam_low", 0.2),
                    "smote_lam_high": getattr(_CLI_ARGS, "smote_lam_high", 0.8),
                    "smote_noise": getattr(_CLI_ARGS, "smote_noise", 0.0),
                    "smote_max_mult": getattr(_CLI_ARGS, "smote_max_mult", 3.0),
                },
                "metrics": {
                    "acc": acc,
                    "f1_macro": f_macro,
                    "f1_micro": f_micro,
                    "match_acc_proxy": match_acc,
                },
            }
            ref_path = out_dir / "modelrefinedlogregsmote.pt"
            torch.save(refined, ref_path)
            print(f"[similarity] Saved refined similarity checkpoint to: {ref_path}")
    except Exception as e:
        print(f"[similarity] Warning: failed to compute image–title similarity/match: {e}")

    # ----- Confusion matrix (CSV + PNG) -----
    labels_all = np.arange(len(classes))
    cm = confusion_matrix(y_te, y_pr, labels=labels_all)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(out_dir / "confusion_matrix_full.csv")
    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm[np.isnan(cm_norm)] = 0.0
    cmn_df = pd.DataFrame(cm_norm, index=classes, columns=classes)
    cmn_df.to_csv(out_dir / "confusion_matrix_normalized.csv")
    print(f"\n[confusion] saved CSVs to: {out_dir/'confusion_matrix_full.csv'} and {out_dir/'confusion_matrix_normalized.csv'}")

    # Plot a manageable subset (top N classes by test support) for readability
    support = cm.sum(axis=1)
    if cfg.cm_top_classes and cfg.cm_top_classes < len(classes):
        top_idx = np.argsort(-support)[:cfg.cm_top_classes]
        cm_plot = cm_norm[np.ix_(top_idx, top_idx)]
        names_plot = [classes[i] for i in top_idx]
        title = f"Confusion Matrix (normalized) — top {cfg.cm_top_classes} by support"
    else:
        cm_plot = cm_norm
        names_plot = list(classes)
        title = "Confusion Matrix (normalized)"

    png_path = out_dir / "confusion_matrix.png"
    _plot_confusion_png(cm_plot, names_plot, png_path, title)
    print(f"[confusion] PNG saved to: {png_path}")

    # ----- Top confusing pairs -----
    off = cm.copy()
    np.fill_diagonal(off, 0)
    triples = [(i, j, off[i, j]) for i in range(off.shape[0]) for j in range(off.shape[1]) if off[i, j] > 0]
    triples.sort(key=lambda x: x[2], reverse=True)
    print("\n--- Top 15 confusing class pairs (true → predicted : count) ---")
    for i, (ti, pj, cnt) in enumerate(triples[:15], 1):
        print(f"{i:2d}. {classes[ti]}  →  {classes[pj]} : {cnt}")

    # ----- Per-class report -----
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(y_te, y_pr, labels=labels_all, average=None, zero_division=0)
    per_df = pd.DataFrame({
        "class": classes,
        "support": per_sup,
        "precision": per_p,
        "recall": per_r,
        "f1": per_f1
    }).sort_values(["f1","support"], ascending=[True, False])
    per_df.to_csv(out_dir / "per_class_report.csv", index=False)
    print(f"[per-class] report saved to: {out_dir/'per_class_report.csv'}")
    print("\n[per-class] worst 10 by F1:")
    print(per_df.head(10).to_string(index=False))

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="ABO Image↔Title (no-HF) CLIP + retrieval & classification eval (multilingual char n-gram)")

    # Modes
    ap.add_argument("--build-index", action="store_true", help="Scan ABO listings + images to write index CSV")
    ap.add_argument("--make-splits", action="store_true", help="Create train/val/test splits by item_id")
    ap.add_argument("--train", action="store_true", help="Train CLIP-style model")
    ap.add_argument("--eval", action="store_true", help="Evaluate retrieval on a split (VAL or TEST)")
    ap.add_argument("--infer", action="store_true", help="Quick inference (image2text/text2image)")
    ap.add_argument("--eval-cls", action="store_true", help="Train classifier on TRAIN embeddings and eval on TEST")

    # Paths
    ap.add_argument("--listings-dir", type=str)
    ap.add_argument("--images-root", type=str)
    ap.add_argument("--out-dir", type=str)
    ap.add_argument("--index-csv", type=str)
    ap.add_argument("--splits-csv", type=str)

    # Data
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--max-text-len", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--min-title-words", type=int)
    ap.add_argument("--lowercase", action="store_true")
    ap.add_argument("--no-lowercase", dest="lowercase", action="store_false")
    ap.add_argument("--remove-sku-like", action="store_true")
    ap.add_argument("--no-remove-sku-like", dest="remove_sku_like", action="store_false")
    ap.add_argument("--dedupe-pairs", action="store_true")
    ap.add_argument("--no-dedupe-pairs", dest="dedupe_pairs", action="store_false")
    ap.add_argument("--categories-subset", type=str)
    ap.add_argument("--english-only", action="store_true")

    # Model
    ap.add_argument("--text-backbone", type=str)
    ap.add_argument("--text-vocab-size", type=int)
    ap.add_argument("--text-dim", type=int)
    ap.add_argument("--proj-dim", type=int)
    ap.add_argument("--proj-hidden", type=int)
    ap.add_argument("--temperature-init", type=float)
    ap.add_argument("--tau-min", type=float)
    ap.add_argument("--tau-max", type=float)
    ap.add_argument("--freeze-tau", action="store_true")
    ap.add_argument("--tau-freeze-epochs", type=int, default=None, help="Freeze τ for first N epochs")

    # Train
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--accum-steps", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr-head", type=float)
    ap.add_argument("--lr-backbone", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--warmup-steps", type=int)
    ap.add_argument("--no-warmup-auto", dest="warmup_auto", action="store_false")
    ap.add_argument("--no-cosine-decay", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ckpt-every", type=int)
    ap.add_argument("--clip-grad", type=float)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--log-every", type=int)

    # EMA / LLRD
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--ema-decay", type=float, default=None)
    ap.add_argument("--use-llrd", action="store_true")
    ap.add_argument("--llrd-decay", type=float, default=None)

    # Retrieval Eval / Infer
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--mode", choices=["image2text","text2image"], default="image2text")
    ap.add_argument("--query", type=str, help="path to image or a title string")
    ap.add_argument("--ckpt", type=str, help="checkpoint path for eval/infer/eval-cls")
    ap.add_argument("--retrieval-split", choices=["val","test"], default="val",
                    help="Which split to evaluate retrieval on (val or test).")

    # Classification Eval options
    ap.add_argument("--cls-backbone", choices=["image","text"], default="image",
                    help="Which embeddings to classify (image/text)")
    ap.add_argument("--cls-model", choices=["logreg","knn","svm","cosine"], default="logreg",
                    help="Classifier on top of embeddings")
    ap.add_argument("--knn-k", type=int, default=5, help="k for KNN when --cls-model knn")
    ap.add_argument("--topk", type=int, default=0, help="Compute Top-k accuracy if >0")
    ap.add_argument("--cos-temp", type=float, default=0.07, help="Temperature for cosine head (softmax over cosines)")
    ap.add_argument("--tta-crops", type=int, default=0, help="TTA crops for image embeddings (0/2/3)")
    ap.add_argument("--no-l2norm-before-cls", dest="l2norm_before_cls", action="store_false")
    ap.add_argument("--no-cache", dest="use_cache", action="store_false")
    ap.add_argument("--temp-scale", action="store_true", help="Enable temperature scaling on classifier scores (if available)")

    # Caps
    ap.add_argument("--cap-train", type=int, default=None, help="Cap number of TRAIN items/rows (see --cap-by-item)")
    ap.add_argument("--cap-val",   type=int, default=None, help="Cap number of VAL items/rows")
    ap.add_argument("--cap-test",  type=int, default=None, help="Cap number of TEST items/rows")
    ap.add_argument("--cap-by-item", action="store_true", help="Cap by unique item_id instead of rows")

    # Confusion plot options
    ap.add_argument("--cm-top-classes", type=int, default=None, help="Override CFG.cm_top_classes (0=plot all classes)")

    # --- SMOTE options for classification (NEW) ---
    ap.add_argument("--smote", action="store_true",
                    help="Apply SMOTE-style upsampling in embedding space before training the classifier")
    ap.add_argument("--smote-target", type=int, default=0,
                    help="Upsample each class to at least this many train samples (0 = disabled)")
    ap.add_argument("--smote-per-real", type=float, default=0.0,
                    help="If >0, make ~this many synthetic per real (e.g., 0.5 => +50%)")
    ap.add_argument("--smote-k", type=int, default=5, help="Same-class neighbors for SMOTE")
    ap.add_argument("--smote-lam-low", type=float, default=0.2)
    ap.add_argument("--smote-lam-high", type=float, default=0.8)
    ap.add_argument("--smote-noise", type=float, default=0.0, help="Gaussian noise std added to synthetic vectors")
    ap.add_argument("--smote-max-mult", type=float, default=3.0,
                    help="Safety cap: max new size per class <= (1+max_mult)*original")

    # Cropping options
    ap.add_argument("--crop-mode", type=str, choices=["none", "center_zoom"], default=None,
                    help="Optional eval-time cropping mode for images")
    ap.add_argument("--crop-scale", type=float, default=None,
                    help="Central crop scale (0–1) for center_zoom mode (e.g., 0.7)")

    ap.set_defaults(lowercase=True, remove_sku_like=False, dedupe_pairs=False, grad_ckpt=True, warmup_auto=True, l2norm_before_cls=True)
    args = ap.parse_args()

    cfg = CFG()
    for k, v in vars(args).items():
        if v is None: continue
        if hasattr(cfg, k.replace("-", "_")):
            setattr(cfg, k.replace("-", "_"), v)
        elif hasattr(cfg, k):
            setattr(cfg, k, v)
    if args.no_cosine_decay: cfg.cosine_decay = False
    if args.no_amp: cfg.amp = False
    if args.tau_freeze_epochs is not None: cfg.tau_freeze_epochs = args.tau_freeze_epochs
    if args.ema_decay is not None: cfg.ema_decay = args.ema_decay
    if args.llrd_decay is not None: cfg.llrd_decay = args.llrd_decay

    # Wire caps (only override if provided; defaults are 0 = uncapped)
    if args.cap_train is not None: cfg.cap_train = args.cap_train
    if args.cap_val   is not None: cfg.cap_val   = args.cap_val
    if args.cap_test  is not None: cfg.cap_test  = args.cap_test
    if args.cap_by_item:           cfg.cap_by_item = True
    if args.cm_top_classes is not None: cfg.cm_top_classes = args.cm_top_classes

    if cfg.out_dir:
        ensure_dir(Path(cfg.out_dir))
        if not args.index_csv:
            cfg.index_csv = str(Path(cfg.out_dir) / "abo_index.csv")
        if not args.splits_csv:
            cfg.splits_csv = str(Path(cfg.out_dir) / "abo_splits.csv")

    # propagate some eval-only flags into cfg for convenience
    cfg.topk = args.topk
    cfg.tta_crops = args.tta_crops
    cfg.l2norm_before_cls = args.l2norm_before_cls

    # ensure args see the final crop settings
    if args.crop_mode is None:
        args.crop_mode = cfg.crop_mode
    else:
        cfg.crop_mode = args.crop_mode
    if args.crop_scale is None:
        args.crop_scale = cfg.crop_scale
    else:
        cfg.crop_scale = args.crop_scale

    # expose args module-wide
    global _CLI_ARGS
    _CLI_ARGS = args

    return cfg, args

def main():
    cfg, args = parse_args()
    set_seed(cfg.seed)
    print("[cfg]", cfg)

    if args.build_index:
        build_index(cfg)

    if args.make_splits:
        if not Path(cfg.index_csv).exists():
            raise SystemExit("Missing index CSV. Run with --build-index first.")
        make_splits(cfg)

    if args.train:
        if not Path(cfg.splits_csv).exists():
            raise SystemExit("Missing splits CSV. Run with --make-splits first.")
        run_train(cfg)

    if args.eval:
        if not Path(cfg.splits_csv).exists():
            raise SystemExit("Missing splits CSV.")
        if not args.ckpt:
            raise SystemExit("Provide --ckpt to evaluate a saved model.")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try: torch.set_float32_matmul_precision('medium')
        except Exception: pass

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        mcfg = ckpt.get("cfg", asdict(cfg))
        model = DualEncoder(
            vocab_size=mcfg.get("text_vocab_size", cfg.text_vocab_size),
            text_dim=mcfg.get("text_dim", cfg.text_dim),
            proj_hidden=mcfg.get("proj_hidden", cfg.proj_hidden),
            proj_dim=mcfg.get("proj_dim", cfg.proj_dim),
            temperature_init=mcfg.get("temperature_init", cfg.temperature_init),
            grad_ckpt=mcfg.get("grad_ckpt", cfg.grad_ckpt),
            tau_min=mcfg.get("tau_min", cfg.tau_min),
            tau_max=mcfg.get("tau_max", cfg.tau_max),
            freeze_tau=mcfg.get("freeze_tau", cfg.freeze_tau),
        )
        model.load_state_dict(ckpt["model"]); model.to(device)
        r, mr, nd = eval_retrieval_split(cfg, model, args.retrieval_split, device)
        SPL = args.retrieval_split.upper()
        print(f"[{SPL}] R@1={r[1]:.3f} R@5={r[5]:.3f} R@10={r[10]:.3f} MedR={mr:.1f} NDCG@10={nd:.3f}")

    if args.infer:
        if not (args.ckpt and args.query):
            raise SystemExit("Provide --ckpt and --query for --infer.")
        run_infer(cfg, args.ckpt, args.mode, args.query)

    if args.eval_cls:
        if not args.ckpt:
            raise SystemExit("Provide --ckpt for --eval-cls.")
        if not Path(cfg.splits_csv).exists():
            raise SystemExit("Missing splits CSV. Run with --make-splits first.")
        # Expose cos-temp to cosine head via env for simplicity
        os.environ["COS_TEMP"] = str(args.cos_temp)
        eval_classification(cfg, args.ckpt, backbone=args.cls_backbone, cls_model=args.cls_model,
                            knn_k=args.knn_k, use_cache=args.use_cache, temp_scale=args.temp_scale)

if __name__ == "__main__":
    main()

