"""Build the new-dish test: hide whole dishes from training, then test on them.

    python -m newdish.make_folds EXPORT_ROOT SPLIT.json OUTPUT.json

Rules
- Photos whose item numbers have gaps are left out: the labelling pipeline dropped something there, so a
  hidden dish could be on the plate without a label.
- A dish can be hidden if it has enough clean test items, from enough separate moments (blocks), and enough
  blocks to take example photos from. A dish in more than --max-train-share of the training photos is never
  hidden, because hiding it would change the training set too much (rice).
- Training photos that show a hidden dish are removed for that fold.
- Every route gets the same menu and the same example crops. Examples come only from training photos, are drawn
  at random (not by DINO centrality, which would favour DINO), and come from different blocks where possible.
  The first example is the 1-example setting, the first three are the 3-example setting.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def clean_photos(by_image):
    """Photos whose item numbers run 0, 1, 2, ... A dish dropped from the END of a list leaves no gap."""
    return {i for i, rows in by_image.items() if sorted(r["src_item_index"] for r in rows) == list(range(len(rows)))}


def choose_folds(rows, split, blocks, clean, *, n_folds, min_test_items, min_test_blocks, min_example_blocks, max_train_share, seed):
    test_items, test_blocks, train_blocks, train_photos = Counter(), defaultdict(set), defaultdict(set), defaultdict(set)
    for r in rows:
        image, dish = r["src_image_id"], r["class_slug"]
        if image not in clean:
            continue
        if split[image] == "test":
            test_items[dish] += 1
            test_blocks[dish].add(blocks[image])
        elif split[image] == "train":
            train_blocks[dish].add(blocks[image])
            train_photos[dish].add(image)
    n_train = sum(split[i] == "train" for i in clean)
    ok = [d for d in sorted(test_items) if test_items[d] >= min_test_items and len(test_blocks[d]) >= min_test_blocks
          and len(train_blocks[d]) >= min_example_blocks and len(train_photos[d]) <= max_train_share * n_train]
    if len(ok) < n_folds:
        raise ValueError(f"only {len(ok)} dishes can be hidden")
    # Deal dishes out from most to least common, in random order within each round, so folds are balanced.
    ok.sort(key=lambda d: (-test_items[d], d))
    rng, folds = random.Random(seed), [[] for _ in range(n_folds)]
    for start in range(0, len(ok), n_folds):
        order = rng.sample(range(n_folds), n_folds)
        for dish, k in zip(ok[start:start + n_folds], order):
            folds[k].append(dish)
    return [sorted(f) for f in folds]


def choose_examples(rows, split, blocks, clean, *, per_dish, seed, bad=()):
    pools = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["sample_id"]):
        if split[r["src_image_id"]] == "train" and r["sample_id"] not in bad:
            pools[r["class_slug"]].append(r)
    out = {}
    for dish in sorted({r["class_slug"] for r in rows}):
        pool = pools[dish]
        random.Random(f"{seed}:{dish}").shuffle(pool)
        pool.sort(key=lambda r: r["src_image_id"] not in clean)  # clean photos first, order otherwise random
        chosen, used = [], set()
        for allow_repeat in (False, True):
            for r in pool:
                if len(chosen) < per_dish and r not in chosen and (allow_repeat or blocks[r["src_image_id"]] not in used):
                    chosen.append(r)
                    used.add(blocks[r["src_image_id"]])
        out[dish] = chosen
    return out


def photo_box(root, row):
    """Exported boxes are in mask pixels; return photo pixels."""
    with Image.open(root / row["image_path"]) as photo, Image.open(root / row["mask_path"]) as mask:
        sx, sy = photo.width / mask.width, photo.height / mask.height
    x1, y1, x2, y2 = row["bbox"]
    return [round(v, 1) for v in (x1 * sx, y1 * sy, x2 * sx, y2 * sy)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_root", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--exclude", nargs="*", default=[], help="image ids never used (private content)")
    p.add_argument("--bad-examples", nargs="*", default=[], help="sample ids a person found to be mislabelled or mixed")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--min-test-items", type=int, default=8)
    p.add_argument("--min-test-blocks", type=int, default=4)
    p.add_argument("--min-example-blocks", type=int, default=3)
    p.add_argument("--max-train-share", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=420)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"{a.output} exists; a test definition is never overwritten")
    frozen = json.loads(a.split.read_text(encoding="utf-8"))
    manifest = json.loads((a.export_root / "manifest.json").read_text(encoding="utf-8"))
    if frozen.get("frozen") is not True or frozen["dataset_hash"] != manifest["content_hash_sha8"]:
        raise SystemExit("the split is not a frozen split of this dataset")
    split, blocks = frozen["split_mapping"], frozen["block_of_image"]
    rows = [json.loads(line) for line in (a.export_root / "items.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["src_image_id"] not in set(a.exclude)]
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["src_image_id"]].append(r)
    clean = clean_photos(by_image)
    folds = choose_folds(rows, split, blocks, clean, n_folds=a.folds, min_test_items=a.min_test_items, min_test_blocks=a.min_test_blocks,
                         min_example_blocks=a.min_example_blocks, max_train_share=a.max_train_share, seed=a.seed)
    train = sorted(i for i in clean if split[i] == "train")
    dishes = {i: {r["class_slug"] for r in v} for i, v in by_image.items()}
    cards = {}
    for name in ("dev", "test"):
        cards[name] = [{"image_id": i, "image_path": by_image[i][0]["image_path"], "block": blocks[i],
                        "items": [{"dish": r["class_slug"], "bbox": photo_box(a.export_root, r)} for r in by_image[i]]}
                       for i in sorted(clean) if split[i] == name]
    examples = choose_examples(rows, split, blocks, clean, per_dish=a.examples, seed=a.seed, bad=set(a.bad_examples))
    # Box crops of the photo, like the crops to be named. The exported crops have a blacked-out background.
    examples = {d: [{"sample_id": r["sample_id"], "image_path": r["image_path"], "bbox": photo_box(a.export_root, r)} for r in v]
                for d, v in examples.items()}
    payload = {
        "dataset_hash": frozen["dataset_hash"], "split_file": a.split.name,
        "rules": {k: getattr(a, k) for k in ("min_test_items", "min_test_blocks", "min_example_blocks", "max_train_share", "seed")},
        "menu": dict(sorted({r["class_slug"]: r["class_display_name"] for r in rows}.items())),
        "examples": examples, "bad_examples": sorted(a.bad_examples),
        "folds": [{"hidden": h, "train_image_ids": [i for i in train if not dishes[i] & set(h)]} for h in folds],
        "dev": cards["dev"], "test": cards["test"],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"test photos {len(cards['test'])}, dev {len(cards['dev'])}, clean train {len(train)}")
    for k, f in enumerate(payload["folds"]):
        n = sum(bool({x["dish"] for x in c["items"]} & set(f["hidden"])) for c in cards["test"])
        print(f"fold {k}: train {len(f['train_image_ids'])}, test photos with a hidden dish {n}, hidden {', '.join(f['hidden'])}")
    print("dishes with fewer examples than asked:", {d: len(v) for d, v in payload["examples"].items() if len(v) < a.examples})


if __name__ == "__main__":
    main()
