"""Pick the test photos that people label, and write them in a fixed shuffled order.

Takes every test photo with 3+ machine labels, then random photos with 2 and with 1. `weight` is how many
test photos each chosen one stands for; use it to get scores for the whole test split.
The labelling page never shows the machine labels or the group.
"""
import argparse, json, random
from collections import Counter, defaultdict
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("export_root", type=Path)
p.add_argument("split", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--exclude", nargs="*", default=[], help="photo ids never used (private content)")
p.add_argument("--total", type=int, default=400)
p.add_argument("--two-item", type=int, default=150)
p.add_argument("--seed", type=int, default=420)
a = p.parse_args()
if a.output.exists():
    raise SystemExit(f"{a.output} exists; a labelling sample is never overwritten")
split = json.loads(a.split.read_text())
rows = [json.loads(l) for l in (a.export_root / "items.jsonl").open()]
count = Counter(r["src_image_id"] for r in rows)
groups = defaultdict(list)
for i, s in sorted(split["split_mapping"].items()):
    if s == "test" and i not in set(a.exclude):
        groups[min(count[i], 3)].append(i)
rng = random.Random(a.seed)
take = {3: len(groups[3]), 2: min(a.two_item, len(groups[2]))}
take[1] = a.total - take[3] - take[2]
if take[1] > len(groups[1]):
    raise SystemExit("not enough one-item photos")
photos = []
for g, n in take.items():
    photos += [{"image_id": i, "weight": len(groups[g]) / n, "block": split["block_of_image"][i]} for i in rng.sample(groups[g], n)]
rng.shuffle(photos)
dishes = sorted({(r["class_slug"], r["class_display_name"]) for r in rows})
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps({"dataset_hash": split["dataset_hash"], "seed": a.seed, "taken_by_machine_count": take,
    "dishes": [{"slug": s, "name": n} for s, n in dishes], "photos": photos}, indent=1) + "\n")
print("taken", take, "total", len(photos), "dishes", len(dishes))
