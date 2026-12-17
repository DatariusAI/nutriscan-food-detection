"""NutriScan core: one inference pipeline shared by the Streamlit and Gradio apps.

It is the pipeline selected in the Milestone 2 notebook (Sections 14-20):
  1. YOLO11s detector finds each food item (trained on the Grounding DINO boxes, Part A).
  2. Each item is cropped and named by CLIP ViT-B/16 + a linear probe (the selected classifier),
     retrained on detected crops; a single-item plate also blends in the whole-photo probe (Section 16).
     If the detector finds no box, the whole photo is classified instead.
  3. If the best answer is below the confidence gate, the app says it does not know the dish;
     if the top two answers are close, it offers "did you mean ...?".
  4. The dish name is looked up in the nutrition table.
"""
import json, os, time, urllib.request
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/DatariusAI/nutriscan-food-detection/main/app/"
HUB_REPO = os.environ.get("NUTRISCAN_MODEL_REPO", "DatariusAI/nutriscan-food-models")
CLIP_ID = "openai/clip-vit-base-patch16"
GATE = 0.45          # below this probability the app does not name the dish
CLOSE = 0.25         # top-1 minus top-2 below this -> "did you mean ...?"


def fetch(rel):
    """Bundled file if present, else download it next to this module (GitHub raw, then the Hugging Face model repo)."""
    p = ROOT / rel
    if p.exists():
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(RAW + rel, p)
        return p
    except Exception:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HUB_REPO, rel))


NUTRI = json.load(open(fetch("nutrition.json")))
METRICS = json.load(open(fetch("metrics.json")))


class NutriScan:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        import torchvision.transforms as T
        from transformers import CLIPVisionModelWithProjection
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.torch = torch
        self.det = YOLO(str(fetch("weights/detector.pt")))
        self.clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID).eval()   # image half of CLIP only (~350 MB)
        self.tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                             T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])])   # same as the notebook
        z = np.load(fetch("weights/clip_probe.npz"), allow_pickle=False)
        self.classes = [str(c) for c in z["classes"]]
        self.probes = {k: (z[f"coef_{k}"], z[f"intercept_{k}"]) for k in ("crop", "whole")}

    def classify(self, crops, which="crop"):
        """CLIP image features -> linear probe ('crop' or 'whole') -> softmax probabilities, one row per image."""
        with self.torch.no_grad():
            x = self.torch.stack([self.tf(c.convert("RGB")) for c in crops])
            f = self.clip(pixel_values=x).image_embeds
            f = self.torch.nn.functional.normalize(f, dim=-1).numpy()
        W, b = self.probes[which]
        z = f @ W.T + b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def analyse(self, img, conf=0.45, portion=1.0):
        """Detect, crop, classify and look up nutrition. Returns items and milliseconds taken."""
        img = img.convert("RGB"); t0 = time.time()
        r = self.det.predict(img, conf=conf, iou=0.5, imgsz=640, verbose=False)[0]
        boxes = [[int(v) for v in b.xyxy[0].tolist()] for b in r.boxes]
        boxes = [b for b in boxes if b[2] - b[0] > 8 and b[3] - b[1] > 8]
        if boxes:
            crops = [img.crop(tuple(b)) for b in boxes]
            P = self.classify(crops, "crop")
            if len(crops) == 1:                                # one item on the plate: blend in the whole-photo view
                P = (P + self.classify([img], "whole")) / 2
        else:                                                  # no box found: name the whole photo, still behind the gate
            boxes, crops = [[0, 0, img.width, img.height]], [img]
            P = self.classify([img], "whole")
        items = []
        for b, crop, p in zip(boxes, crops, P):
            top = np.argsort(p)[::-1][:2]
            lab, sc, alt, sc2 = self.classes[top[0]], float(p[top[0]]), self.classes[top[1]], float(p[top[1]])
            if sc < GATE:
                continue                                       # unknown food: do not guess
            n = NUTRI[lab]
            items.append(dict(label=lab, conf=sc, box=tuple(b), crop=crop,
                              alt=alt if sc - sc2 < CLOSE else None, alt_conf=sc2,
                              **{k: (v * portion if isinstance(v, (int, float)) else v) for k, v in n.items()}))
        return items, (time.time() - t0) * 1000


def pretty(name):
    return name.replace("_", " ").title()
