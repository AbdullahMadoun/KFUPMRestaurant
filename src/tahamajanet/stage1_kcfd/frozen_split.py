"""One locked train/dev/test split, shared by every stage.

A frozen split file has ``"frozen": true``. It is used exactly as written or rejected with an error;
it is never recomputed or overwritten, whatever seed and ratios the run was started with.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

SPLIT_NAMES = {"train", "dev", "test"}


def load_frozen_split(path: str | Path, *, dataset_hash: str, image_ids: Iterable[str]) -> Optional[Dict[str, str]]:
    """Return image_id -> split, or None when the file is absent or is an ordinary cached split."""
    path = Path(path)
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("frozen") is not True:
        return None
    if str(payload.get("dataset_hash", "")) != str(dataset_hash):
        raise ValueError(f"{path}: split is for dataset {payload.get('dataset_hash')!r}, not {dataset_hash!r}")
    mapping = {str(k): str(v) for k, v in (payload.get("split_mapping") or {}).items()}
    bad = sorted(set(mapping.values()) - SPLIT_NAMES)
    if bad:
        raise ValueError(f"{path}: unknown split names {bad}")
    missing = sorted(set(map(str, image_ids)) - set(mapping))
    if missing:
        raise ValueError(f"{path}: {len(missing)} images have no split, e.g. {missing[:3]}")
    return mapping


def is_frozen_split(path: str | Path) -> bool:
    path = Path(path)
    return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("frozen") is True
