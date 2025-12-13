#!/usr/bin/env python3
import os
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import torch
from torchvision import transforms
import torch.nn.functional as F

from abo_clip_all_in_one import DualEncoder, CharNGramHasher

BASE_DIR = Path(__file__).resolve().parent
CKPT_PATH = BASE_DIR / "best.pt"
CLIP_MODEL = None
CLIP_DEVICE = None
CLIP_HASHER = None
CLIP_TFM = None
CLIP_MAX_TEXT_LEN = 128
CLIP_VOCAB_SIZE = 50000
CLIP_IMG_SIZE = 224

app = Flask(__name__)

CORS(app, resources={
    r"/clip/*": {"origins": "*"},
    r"/health": {"origins": "*"},
})
def load_clip_model():
    global CLIP_MODEL, CLIP_DEVICE, CLIP_HASHER, CLIP_TFM
    global CLIP_MAX_TEXT_LEN, CLIP_VOCAB_SIZE, CLIP_IMG_SIZE

    if CLIP_MODEL is not None:
        return CLIP_MODEL

    CLIP_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading CLIP model from {CKPT_PATH} on {CLIP_DEVICE}", flush=True)
    if not CKPT_PATH.exists():
        print(f"ERROR: best.pt not found at {CKPT_PATH}", flush=True)
        return None

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cfg_dict = ckpt.get("cfg", {})
    CLIP_VOCAB_SIZE = int(cfg_dict.get("text_vocab_size", 50000))
    text_dim = int(cfg_dict.get("text_dim", 512))
    proj_hidden = int(cfg_dict.get("proj_hidden", 1024))
    proj_dim = int(cfg_dict.get("proj_dim", 512))
    temperature_init = float(cfg_dict.get("temperature_init", 0.07))
    grad_ckpt = bool(cfg_dict.get("grad_ckpt", False))
    tau_min = float(cfg_dict.get("tau_min", 0.05))
    tau_max = float(cfg_dict.get("tau_max", 0.08))
    freeze_tau = bool(cfg_dict.get("freeze_tau", False))

    CLIP_IMG_SIZE = int(cfg_dict.get("img_size", 224))
    CLIP_MAX_TEXT_LEN = int(cfg_dict.get("max_text_len", 128))

    model = DualEncoder(
        vocab_size=CLIP_VOCAB_SIZE,
        text_dim=text_dim,
        proj_hidden=proj_hidden,
        proj_dim=proj_dim,
        temperature_init=temperature_init,
        grad_ckpt=grad_ckpt,
        tau_min=tau_min,
        tau_max=tau_max,
        freeze_tau=freeze_tau,
    )
    model.load_state_dict(ckpt["model"])
    model.to(CLIP_DEVICE)
    model.eval()
    CLIP_MODEL = model

    CLIP_HASHER = CharNGramHasher(
        n_min=3,
        n_max=5,
        vocab_size=CLIP_VOCAB_SIZE,
        max_len=CLIP_MAX_TEXT_LEN,
    )

    CLIP_TFM = transforms.Compose([
        transforms.Resize(256, antialias=True),
        transforms.CenterCrop(CLIP_IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    print("CLIP model loaded and ready.", flush=True)
    return CLIP_MODEL

def _encode_title_to_tensors(title: str):
    assert CLIP_HASHER is not None, "CLIP_HASHER is not initialized"

    ids_list = CLIP_HASHER.encode(title)
    ids = torch.tensor(ids_list, dtype=torch.long).unsqueeze(0)
    attn = torch.ones_like(ids, dtype=torch.long)
    return ids, attn


def _encode_image_file(file_storage):

    assert CLIP_TFM is not None, "CLIP_TFM is not initialized"

    img = Image.open(file_storage.stream).convert("RGB")
    img = CLIP_TFM(img)
    img = img.unsqueeze(0)
    return img


def compute_image_title_similarity(image_file, title: str) -> float:

    if CLIP_MODEL is None:
        raise RuntimeError("CLIP_MODEL is not loaded")

    print(f"title: {title!r}", flush=True)

    img_t = _encode_image_file(image_file).to(CLIP_DEVICE)
    ids_t, attn_t = _encode_title_to_tensors(title)
    ids_t = ids_t.to(CLIP_DEVICE)
    attn_t = attn_t.to(CLIP_DEVICE)

    with torch.no_grad():
        z_img = CLIP_MODEL.encode_image(img_t)
        z_txt = CLIP_MODEL.encode_text(ids_t, attn_t)

        img_norm = z_img.norm(dim=-1).item()
        txt_norm = z_txt.norm(dim=-1).item()
        print(
            f"orms -> img: {img_norm:.4f}, txt: {txt_norm:.4f}",
            flush=True,
        )
        z_img_n = F.normalize(z_img, dim=-1)
        z_txt_n = F.normalize(z_txt, dim=-1)

        sim = torch.sum(z_img_n * z_txt_n, dim=-1).item()
        print(
            f"raw_cosine: {sim:.6f}, percent: {sim * 100:.2f}",
            flush=True,
        )

    return float(sim)


def similarity_to_mismatch_fraction(sim: float) -> float:
    LOW = 0.05
    HIGH = 0.25

    if sim <= LOW:
        return 1.0
    if sim >= HIGH:
        return 0.0
    frac = (HIGH - sim) / (HIGH - LOW)
    return float(max(0.0, min(1.0, frac)))

@app.route("/health", methods=["GET"])
def health():
    ok = CLIP_MODEL is not None
    return jsonify({
        "status": "ok" if ok else "not_ready",
        "clip_loaded": ok,
    })


@app.route("/clip/similarity", methods=["POST"])
def clip_similarity():
    if CLIP_MODEL is None:
        return jsonify({"ok": False, "error": "CLIP model not loaded"}), 500

    if "image" not in request.files:
        return jsonify({"ok": False, "error": "Missing 'image' file"}), 400
    if "title" not in request.form:
        return jsonify({"ok": False, "error": "Missing 'title' field"}), 400

    image_file = request.files["image"]
    title = request.form["title"].strip()
    if not title:
        return jsonify({"ok": False, "error": "Title is empty"}), 400

    try:
        sim = compute_image_title_similarity(image_file, title)
        mismatch_fraction = similarity_to_mismatch_fraction(sim)
        image_score_0_50 = mismatch_fraction * 50.0

        print(
            f"final -> sim={sim:.6f}, "
            f"mismatch_fraction={mismatch_fraction:.3f}, "
            f"image_score_0_50={image_score_0_50:.2f}",
            flush=True,
        )

        return jsonify({
            "ok": True,
            "similarity": sim,
            "mismatch_fraction": mismatch_fraction,
            "image_score_0_50": image_score_0_50,
            "title": title,
        })
    except Exception as e:
        print(f"ERROR computing similarity: {e}", flush=True)
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    load_clip_model()
    app.run(host="0.0.0.0", port=8001, debug=False)
