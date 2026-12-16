"""Build the one frozen split that every stage uses.

Photos come from video, so the same plate is often photographed several times. Photos are ordered by
frame number and cut into blocks wherever more than --gap frames are missing; a block is never
divided between train, dev and test. Blocks are assigned by a seeded search that matches the target
share of each class and of photos with 1, 2 and 3+ labelled items.

    python make_grouped_split.py EXPORT_ROOT OUTPUT.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NAMES = ("train", "dev", "test")


def frame_number(image_id: str) -> int:
    match = re.search(r"frame_(\d+)_", image_id)
    if not match:
        raise ValueError(f"no frame number in {image_id!r}")
    return int(match.group(1))


def make_blocks(image_ids, gap: int) -> list[list[str]]:
    blocks: list[list[str]] = []
    last = None
    for image_id in sorted(image_ids, key=frame_number):
        number = frame_number(image_id)
        if last is None or number - last > gap:
            blocks.append([])
        blocks[-1].append(image_id)
        last = number
    return blocks


def assign_blocks(features: np.ndarray, shares, seed: int, restarts: int = 20) -> np.ndarray:
    """features: blocks x counted things. Returns a split index per block."""
    rng = np.random.default_rng(seed)
    total = features.sum(0)
    target = np.outer(shares, total)
    weight = 1.0 / np.maximum(target, 1.0)  # error relative to the wanted count
    best, best_cost = None, np.inf
    for _ in range(restarts):
        assign = rng.choice(len(shares), size=len(features), p=shares)
        have = np.stack([features[assign == k].sum(0) for k in range(len(shares))])
        cost = (((have - target) ** 2) * weight).sum()
        improved = True
        while improved:
            improved = False
            for block in rng.permutation(len(features)):
                old = assign[block]
                for new in range(len(shares)):
                    if new == old:
                        continue
                    trial = have.copy()
                    trial[old] -= features[block]
                    trial[new] += features[block]
                    trial_cost = (((trial - target) ** 2) * weight).sum()
                    if trial_cost < cost - 1e-9:
                        assign[block], have, cost, old, improved = new, trial, trial_cost, new, True
        if cost < best_cost:
            best, best_cost = assign.copy(), cost
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gap", type=int, default=100)
    parser.add_argument("--shares", type=float, nargs=3, default=(0.70, 0.10, 0.20), metavar=NAMES)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--references-per-class", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists; a frozen split is never overwritten")
    if abs(sum(args.shares) - 1) > 1e-9:
        raise SystemExit("--shares must sum to 1")

    rows = [json.loads(line) for line in (args.export_root / "items.jsonl").open(encoding="utf-8")]
    manifest = json.loads((args.export_root / "manifest.json").read_text(encoding="utf-8"))
    by_image = defaultdict(list)
    for row in rows:
        by_image[str(row["src_image_id"])].append(row)
    blocks = make_blocks(by_image, args.gap)
    slugs = sorted({row["class_slug"] for row in rows})
    features = np.zeros((len(blocks), len(slugs) + 3))
    for b, block in enumerate(blocks):
        for image_id in block:
            for row in by_image[image_id]:
                features[b, slugs.index(row["class_slug"])] += 1
            features[b, len(slugs) + min(len(by_image[image_id]), 3) - 1] += 1
    assign = assign_blocks(features, np.array(args.shares), args.seed)

    mapping = {i: NAMES[assign[b]] for b, block in enumerate(blocks) for i in block}
    references = {}
    for slug in slugs:
        train = [r for r in rows if r["class_slug"] == slug and mapping[str(r["src_image_id"])] == "train"]
        train.sort(key=lambda r: (r["centrality_rank"], r["sample_id"]))
        references[slug] = [r["sample_id"] for r in train[: args.references_per_class]]
    counts = {n: dict(Counter(r["class_slug"] for r in rows if mapping[str(r["src_image_id"])] == n)) for n in NAMES}
    payload = {
        "frozen": True,
        "dataset_version": manifest.get("version"),
        "dataset_hash": manifest["content_hash_sha8"],
        "method": "frame_blocks_v1",
        "gap": args.gap,
        "seed": args.seed,
        "shares": dict(zip(NAMES, args.shares)),
        "n_blocks": {n: int((assign == k).sum()) for k, n in enumerate(NAMES)},
        "n_images": dict(Counter(mapping.values())),
        "class_item_counts": counts,
        "train_reference_sample_ids": references,
        "block_of_image": {i: b for b, block in enumerate(blocks) for i in block},
        "split_mapping": mapping,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("n_blocks", "n_images")}))
    for slug in slugs:
        print(f"{slug:40s}", *(f"{counts[n].get(slug, 0):5d}" for n in NAMES))


if __name__ == "__main__":
    main()
