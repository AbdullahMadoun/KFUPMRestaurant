"""The routes for an unseen restaurant. None of them updates any weights.

  photos : SAM 3 finds food from a generic word, the nearest example photo gives the name.
  menu   : a vision-language model (VLM) reads the photo with the menu and returns dishes with boxes.
  both   : SAM 3 finds food, example photos shortlist dishes, the VLM picks one from the shortlist.

A namer has name(crops) -> dish slugs. A finder has find(photo) -> boxes in photo pixels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from metrics import box_iou
from stage1_kcfd.frame import to_model_frame
from stage1_kcfd.qwen_io import build_user_conversation, processor_batch

UNKNOWN = "__not_on_menu__"  # never equal to a real dish, so it is always scored as wrong


def menu_lookup(text: str, menu: Dict[str, str]) -> str:
    """Exact match with a menu name or slug, ignoring case, spacing and punctuation. Never guesses."""
    key = lambda s: re.sub(r"[\W_]+", " ", str(s).casefold()).strip()
    table = {key(name): slug for slug, name in menu.items()} | {key(slug): slug for slug in menu}
    return table.get(key(text), UNKNOWN)


def json_in(text: str):
    """First complete JSON value in a model's answer, or None (also when the answer was cut off)."""
    for match in re.finditer(r"[\[{]", text):
        try:
            return json.JSONDecoder().raw_decode(text[match.start():])[0]
        except json.JSONDecodeError:
            continue
    return None


def parse_dishes(text: str, menu: Dict[str, str]):
    """Return (items, readable). Items without a usable box keep their name: they still count on the bill."""
    data = json_in(text)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        data = data["items"]
    if not isinstance(data, list):
        return [], False
    items = []
    for row in data:
        if not isinstance(row, dict) or "name" not in row:
            return [], False
        box = row.get("bbox")
        good = isinstance(box, list) and len(box) == 4 and all(type(v) in (int, float) for v in box) and box[2] > box[0] and box[3] > box[1]
        items.append({"dish": menu_lookup(row["name"], menu), "said": str(row["name"])[:80], "bbox": [float(v) for v in box] if good else [0.0] * 4})
    return items, True


def drop_repeats(boxes, scores, iou=0.6) -> List[int]:
    """Indices kept after removing boxes that overlap a higher-scoring one."""
    kept: List[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: -scores[i]):
        if all(box_iou(boxes[i], boxes[j]) < iou for j in kept):
            kept.append(i)
    return kept


class ExampleNamer:
    """Nearest mean of the example photos' features. `examples` maps dish slug -> list of images."""

    def __init__(self, embed, examples: Dict[str, Sequence[Image.Image]]):
        self.embed = embed
        self.dishes = [d for d, images in examples.items() if images]
        self.no_example = [d for d, images in examples.items() if not images]
        if not self.dishes:
            raise ValueError("no example photos")
        self.centres = torch.stack([F.normalize(embed(list(examples[d])).mean(0), dim=-1) for d in self.dishes])

    def shortlist(self, crops: Sequence[Image.Image], k: int) -> List[List[str]]:
        if not crops:
            return []
        order = (self.embed(list(crops)) @ self.centres.T).topk(min(k, len(self.dishes)), dim=-1).indices
        return [[self.dishes[j] for j in row] for row in order.tolist()]

    def name(self, crops):
        return [row[0] for row in self.shortlist(crops, 1)]


class MenuNamer:
    """The VLM names one crop at a time from the whole menu."""

    def __init__(self, ask, menu):
        self.ask, self.menu = ask, menu

    def choose(self, crop, menu):
        names = "\n".join(f"- {n}" for n in menu.values())
        return menu_lookup(self.ask(crop, f"Which dish is in this photo? Choose one from this menu:\n{names}\n"
                                          "Answer with the exact menu name only."), menu)

    def name(self, crops):
        return [self.choose(c, self.menu) for c in crops]


class ShortlistNamer:
    """Example photos shortlist k dishes; the VLM picks one. Falls back to the nearest example if it picks none."""

    def __init__(self, examples: ExampleNamer, vlm: MenuNamer, k: int = 5):
        self.examples, self.vlm, self.k = examples, vlm, k

    def name(self, crops):
        out = []
        for crop, dishes in zip(crops, self.examples.shortlist(crops, self.k)):
            # Menu order, not similarity order, so the VLM gets no hint about the ranking.
            picked = self.vlm.choose(crop, {d: n for d, n in self.vlm.menu.items() if d in dishes})
            out.append(dishes[0] if picked == UNKNOWN else picked)
        return out


MENU_PROMPT = """List every dish and drink on the plate in this photo.
Use only names from this menu:
{names}
One dish is one item, however many pieces it has. List a dish twice only if there are two separate servings.
Return only JSON: {{"items": [{{"name": "<exact menu name>", "bbox": [x1, y1, x2, y2]}}]}}"""


def read_plate(ask, photo: Image.Image, menu: Dict[str, str]):
    """Menu route: one VLM call for the whole photo. Returns (items, readable, raw answer)."""
    raw = ask(photo, MENU_PROMPT.format(names="\n".join(f"- {n}" for n in menu.values())))
    items, readable = parse_dishes(raw, menu)
    _, (sx, sy) = to_model_frame(photo)  # `ask` resizes the same way; move boxes back to photo pixels
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        item["bbox"] = [x1 / sx, y1 / sy, x2 / sx, y2 / sy]
    return items, readable, raw


# ── Real models. Each needs a GPU and downloaded weights. ────────────────────


class DinoEmbedder:
    def __init__(self, model_id: str = "facebook/dinov2-large", device: str = "cuda", batch: int = 32):
        from transformers import AutoImageProcessor, AutoModel
        self.processor, self.device, self.batch = AutoImageProcessor.from_pretrained(model_id), device, batch
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def __call__(self, images):
        parts = []
        for i in range(0, len(images), self.batch):
            inputs = self.processor(images=[im.convert("RGB") for im in images[i:i + self.batch]], return_tensors="pt").to(self.device)
            parts.append(F.normalize(self.model(**inputs).last_hidden_state[:, 0].float(), dim=-1).cpu())
        return torch.cat(parts)


class Sam3Finder:
    """Finds food from generic words, never dish names, so it knows nothing about the menu."""

    def __init__(self, words=("food",), threshold: float = 0.3, model_id: str = "facebook/sam3", device: str = "cuda"):
        from transformers import Sam3Model, Sam3Processor
        self.words, self.threshold, self.device = tuple(words), threshold, device
        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def find(self, photo: Image.Image) -> List[List[float]]:
        boxes, scores = [], []
        for word in self.words:
            inputs = self.processor(images=photo, text=word, return_tensors="pt").to(self.device)
            found = self.processor.post_process_object_detection(self.model(**inputs), threshold=self.threshold,
                                                                 target_sizes=[(photo.height, photo.width)])[0]
            boxes += found["boxes"].float().cpu().tolist()
            scores += found["scores"].float().cpu().tolist()
        w, h = photo.size
        boxes = [[min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)] for b in boxes]
        keep = [i for i, b in enumerate(boxes) if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
        boxes, scores = [boxes[i] for i in keep], [scores[i] for i in keep]
        return [boxes[i] for i in drop_repeats(boxes, scores)]


class QwenAsker:
    """ask(image, prompt) -> text. Only Qwen2.5-VL: its boxes are pixels of the resized image (newer Qwens differ)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", adapter: str | None = None, device: str = "cuda", max_new_tokens: int = 768):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.processor, self.device, self.max_new_tokens = AutoProcessor.from_pretrained(model_id), device, max_new_tokens
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, image: Image.Image, prompt: str) -> str:
        image, _ = to_model_frame(image.convert("RGB"))
        batch = processor_batch(self.processor, [build_user_conversation(image, prompt)], add_generation_prompt=True, fallback_images=[image]).to(self.device)
        out = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def load_examples(root: Path, folds: dict, count: int) -> Dict[str, List[Image.Image]]:
    out = {}
    for dish, rows in folds["examples"].items():
        out[dish] = []
        for row in rows[:count]:
            with Image.open(root / row["image_path"]) as im:
                out[dish].append(im.convert("RGB").crop(tuple(row["bbox"])))
    return out
