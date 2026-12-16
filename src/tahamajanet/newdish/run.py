"""Run one route over the new-dish test and write prediction lines for newdish.score.

    python -m newdish.run EXPORT_ROOT FOLDS.json OUT_DIR --route photos|menu|both --task naming|full [--examples 1|3]

Pick --threshold and --words on --part dev, then run --part test once. A stopped run continues where it left off.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from newdish import routes


def predict(card, photo, *, task, namer=None, finder=None, ask=None, menu=None):
    if task == "naming":
        return {"names": namer.name([photo.crop(tuple(x["bbox"])) for x in card["items"]])}
    if finder is None:
        items, readable, raw = routes.read_plate(ask, photo, menu)
        return {"items": items, "readable": readable, "raw": raw}
    boxes = finder.find(photo)
    return {"items": [{"dish": d, "bbox": b} for d, b in zip(namer.name([photo.crop(tuple(b)) for b in boxes]), boxes)]}


def run(cards, root, output, settings, **parts):
    """Appends one line per photo. Refuses to continue a file that was made with other settings."""
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = output.with_suffix(".settings.json")
    if output.exists() and (not meta.exists() or json.loads(meta.read_text()) != settings):
        raise SystemExit(f"{output} was made with other settings; use a new folder")
    meta.write_text(json.dumps(settings, indent=1) + "\n")
    done = {json.loads(line)["image_id"] for line in output.open(encoding="utf-8")} if output.exists() else set()
    with output.open("a", encoding="utf-8") as f:
        for card in cards:
            if card["image_id"] in done:
                continue
            with Image.open(root / card["image_path"]) as im:
                photo = im.convert("RGB")
            start = time.perf_counter()
            row = predict(card, photo, **parts)
            row = {"image_id": card["image_id"], **({"fold": settings["fold"]} if settings["fold"] is not None else {}), **row,
                   "seconds": round(time.perf_counter() - start, 3)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_root", type=Path)
    p.add_argument("folds", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--route", choices=("photos", "menu", "both"), required=True)
    p.add_argument("--task", choices=("naming", "full"), required=True)
    p.add_argument("--part", choices=("dev", "test"), default="dev")
    p.add_argument("--examples", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--encoder", default="facebook/dinov2-large")
    p.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--adapter", help="LoRA weights tuned without the hidden dishes; needs --fold")
    p.add_argument("--fold", type=int, help="only for a model tuned on that fold")
    p.add_argument("--words", nargs="+", default=["food"])
    p.add_argument("--threshold", type=float, default=0.3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if (a.adapter is None) != (a.fold is None):
        p.error("--adapter and --fold go together")
    folds = json.loads(a.folds.read_text(encoding="utf-8"))
    menu, vlm, examples, finder = folds["menu"], None, None, None
    if a.route != "menu":
        examples = routes.ExampleNamer(routes.DinoEmbedder(a.encoder), routes.load_examples(a.export_root, folds, a.examples))
        print("dishes without any example photo:", examples.no_example)
    if a.route != "photos":
        vlm = routes.MenuNamer(routes.QwenAsker(a.vlm, a.adapter), menu)
    namer = {"photos": examples, "menu": vlm, "both": vlm and examples and routes.ShortlistNamer(examples, vlm)}[a.route]
    if a.task == "full" and a.route != "menu":
        finder = routes.Sam3Finder(a.words, a.threshold)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in ("limit", "out_dir", "export_root")}
    settings["dataset_hash"] = folds["dataset_hash"]
    name = f"{a.part}_{a.task}_{a.route}" + (f"_fold{a.fold}" if a.fold is not None else "") + ".jsonl"
    run(folds[a.part][: a.limit], a.export_root, a.out_dir / name, settings, task=a.task, namer=namer, finder=finder, ask=vlm and vlm.ask, menu=menu)


if __name__ == "__main__":
    main()
