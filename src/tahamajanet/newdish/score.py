"""Score the new-dish test. Finding, naming and the full bill are reported separately.

    python -m newdish.score FOLDS.json --naming naming.jsonl --full full.jsonl [--per-fold]

Prediction lines
  naming (true boxes given): {"image_id", "names": [dish slug for each true item, same order]}
  full   (photo only):       {"image_id", "items": [{"dish": slug, "bbox": [x1, y1, x2, y2] in photo pixels}]}
With --per-fold each line also has "fold": k, the fold whose tuned model wrote it. Without it, one untuned model
wrote every line, and "hidden" only means "in the group of dishes that a tuned model would not have seen".
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from metrics import bootstrap_mean, greedy_box_matches, tray_metrics


def index_lines(lines, *, per_fold, n_folds):
    out = {}
    for row in lines:
        if per_fold != ("fold" in row):
            raise ValueError("'fold' must be in every line with --per-fold and in none without it")
        for k in [row["fold"]] if per_fold else range(n_folds):
            if (k, row["image_id"]) in out:
                raise ValueError(f"two predictions for {row['image_id']}")
            out[k, row["image_id"]] = row
    return out


def summary(rows):
    """rows: (value, block, dish or None). Gives the plain mean with a block interval, and the mean over dishes."""
    if not rows:
        return None
    mean, low, high = bootstrap_mean([r[0] for r in rows], [r[1] for r in rows])
    out = {"n": len(rows), "mean": mean, "low": low, "high": high}
    by_dish = defaultdict(list)
    for value, _, dish in rows:
        if dish is not None:
            by_dish[dish].append(value)
    if by_dish:
        per = {d: sum(v) / len(v) for d, v in sorted(by_dish.items())}
        out.update(mean_over_dishes=sum(per.values()) / len(per), per_dish={d: [round(per[d], 4), len(by_dish[d])] for d in per})
    return out


def score(folds, naming=None, full=None, *, per_fold=False, iou=0.5):
    """Hidden-dish rows are pooled over folds (each dish is hidden once). Other dishes are averaged over folds first,
    so an item tested in several folds still counts once."""
    n_folds, out = len(folds["folds"]), {}

    def collect(lines, measure):
        table = index_lines(lines, per_fold=per_fold, n_folds=n_folds)
        hidden_rows, other = defaultdict(list), defaultdict(lambda: defaultdict(list))
        for k, fold in enumerate(folds["folds"]):
            hidden = set(fold["hidden"])
            for card in folds["test"]:
                if (k, card["image_id"]) not in table:
                    raise ValueError(f"no prediction for {card['image_id']} in fold {k}")
                for metric, key, value, dish, is_hidden in measure(card, table[k, card["image_id"]], hidden):
                    if is_hidden:
                        hidden_rows[metric].append((value, card["block"], dish))
                    else:
                        other[metric][card["image_id"], key, card["block"], dish].append(value)
        for metric in sorted(set(hidden_rows) | set(other)):
            rest = [(sum(v) / len(v), block, dish) for (_, _, block, dish), v in other[metric].items()]
            out[metric] = {"hidden": summary(hidden_rows[metric]), "other": summary(rest)}

    def measure_naming(card, row, hidden):
        if len(row["names"]) != len(card["items"]):
            raise ValueError(f"{card['image_id']}: {len(row['names'])} names for {len(card['items'])} items")
        for j, (name, item) in enumerate(zip(row["names"], card["items"])):
            yield "naming_accuracy", j, float(name == item["dish"]), item["dish"], item["dish"] in hidden

    def measure_full(card, row, hidden):
        truth = [x["dish"] for x in card["items"]]
        found = {m.gt_index for m in greedy_box_matches([x["bbox"] for x in row["items"]], [x["bbox"] for x in card["items"]], iou)}
        for j, dish in enumerate(truth):
            yield "found", j, float(j in found), dish, dish in hidden
        tray = tray_metrics([[x["dish"] for x in row["items"]]], [truth])
        shows_hidden = bool(hidden & set(truth))
        yield "exact_list", -1, tray["dish_correct"][0], None, shows_hidden
        yield "right_count", -1, tray["count_exact"][0], None, shows_hidden

    if naming is not None:
        collect(naming, measure_naming)
    if full is not None:
        collect(full, measure_full)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folds", type=Path)
    p.add_argument("--naming", type=Path)
    p.add_argument("--full", type=Path)
    p.add_argument("--per-fold", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    read = lambda f: None if f is None else [json.loads(line) for line in f.open(encoding="utf-8")]
    result = score(json.loads(a.folds.read_text(encoding="utf-8")), read(a.naming), read(a.full), per_fold=a.per_fold)
    for metric, groups in result.items():
        for group, s in groups.items():
            if s:
                extra = f", mean over dishes {s['mean_over_dishes']:.3f}" if "mean_over_dishes" in s else ""
                print(f"{metric:16s} {group:7s} {s['mean']:.3f} [{s['low']:.3f}, {s['high']:.3f}] n={s['n']}{extra}")
    if a.output:
        a.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
