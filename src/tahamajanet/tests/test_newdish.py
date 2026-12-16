import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from newdish import routes
from newdish.make_folds import choose_examples, choose_folds, clean_photos
from newdish.run import run
from newdish.score import score

MENU = {"rice": "rice", "soda_can_top_view": "soda can (top view)", "cake": "cake"}
REAL = Path(__file__).parents[3] / "splits/v3_61ac038c_newdish.json"


def row(image, index, dish):
    return {"src_image_id": image, "src_item_index": index, "class_slug": dish, "sample_id": f"{image}_{index}", "crop_path": "c"}


def test_photo_with_dropped_item_is_not_clean():
    assert clean_photos({"a": [row("a", 0, "x")], "b": [row("b", 1, "x")], "c": [row("c", 0, "x"), row("c", 2, "y")]}) == {"a"}


def test_common_dish_is_never_hidden_and_examples_use_different_blocks():
    rows, split, blocks = [], {}, {}
    for i in range(12):
        image = f"p{i}"
        split[image], blocks[image] = ("test" if i % 2 else "train"), i // 4
        rows += [row(image, 0, "rice"), row(image, 1, ["a", "b", "c"][i // 2 % 3])]
    clean = set(split)
    folds = choose_folds(rows, split, blocks, clean, n_folds=3, min_test_items=2, min_test_blocks=1, min_example_blocks=1, max_train_share=0.5, seed=0)
    assert sorted(sum(folds, [])) == ["a", "b", "c"]
    chosen = choose_examples(rows, split, blocks, clean, per_dish=3, seed=0)["rice"]
    assert len({blocks[c["sample_id"].split("_")[0]] for c in chosen}) == 3
    assert all(split[c["sample_id"].split("_")[0]] == "train" for c in chosen)
    bad = chosen[0]["sample_id"]
    assert bad not in [c["sample_id"] for c in choose_examples(rows, split, blocks, clean, per_dish=3, seed=0, bad={bad})["rice"]]


def test_examples_are_box_crops_of_the_photo(tmp_path):
    photo = Image.new("RGB", (20, 10), (255, 0, 0))
    photo.paste((0, 255, 0), (10, 0, 20, 10))
    photo.save(tmp_path / "a.png")
    loaded = routes.load_examples(tmp_path, {"examples": {"x": [{"image_path": "a.png", "bbox": [10, 0, 20, 10]}]}}, 1)
    assert loaded["x"][0].size == (10, 10) and loaded["x"][0].getpixel((5, 5)) == (0, 255, 0)


@pytest.mark.skipif(not REAL.exists(), reason="no split file")
def test_real_split_hides_what_it_says():
    folds = json.loads(REAL.read_text())
    items = json.loads((REAL.parent / "v3_61ac038c_grouped.json").read_text())["split_mapping"]
    hidden = [d for f in folds["folds"] for d in f["hidden"]]
    assert len(hidden) == len(set(hidden)) and "rice" not in hidden
    assert all(items[i] == "train" for f in folds["folds"] for i in f["train_image_ids"])
    assert all(items[c["image_id"]] == "test" for c in folds["test"])
    assert all(items[e["sample_id"].rsplit("__", 1)[0]] == "train" for v in folds["examples"].values() for e in v)


def test_menu_lookup_is_exact():
    assert routes.menu_lookup("Soda can, top view", MENU) == "soda_can_top_view"
    assert routes.menu_lookup("fried rice", MENU) == routes.UNKNOWN


def test_parse_dishes():
    items, ok = routes.parse_dishes('```json\n{"items": [{"name": "Rice", "bbox": [1, 2, 3, 4]}, {"name": "pizza"}]}\n```', MENU)
    assert ok and [x["dish"] for x in items] == ["rice", routes.UNKNOWN] and items[0]["bbox"] == [1, 2, 3, 4]
    assert routes.parse_dishes('{"items": []}', MENU) == ([], True)
    assert routes.parse_dishes("I see rice", MENU)[1] is False
    assert routes.parse_dishes('{"items": [{"name": "rice", "bbox": [1, 2', MENU) == ([], False)


def colour(images):
    return torch.nn.functional.normalize(torch.tensor([im.convert("RGB").resize((1, 1)).getpixel((0, 0)) for im in images]).float(), dim=-1)


RED, GREEN = Image.new("RGB", (8, 8), (255, 0, 0)), Image.new("RGB", (8, 8), (0, 255, 0))


def test_namers():
    near = routes.ExampleNamer(colour, {"rice": [RED], "cake": [GREEN, GREEN], "soda_can_top_view": []})
    assert near.no_example == ["soda_can_top_view"] and near.name([GREEN, RED]) == ["cake", "rice"] and near.name([]) == []
    both = routes.ShortlistNamer(near, routes.MenuNamer(lambda im, prompt: "cake", MENU), k=1)
    assert both.name([RED]) == ["rice"]            # cake is not on the one-dish shortlist, so the example wins


def test_menu_route_returns_photo_pixels():
    photo = Image.new("RGB", (2016, 2016))
    w, h = routes.to_model_frame(photo)[0].size
    items, ok, _ = routes.read_plate(lambda im, prompt: json.dumps({"items": [{"name": "rice", "bbox": [0, 0, w, h / 2]}]}), photo, MENU)
    assert ok and items[0]["bbox"] == pytest.approx([0, 0, 2016, 1008])


def test_run_resumes_and_rejects_other_settings(tmp_path):
    RED.save(tmp_path / "a.png")
    cards = [{"image_id": i, "image_path": "a.png", "items": [{"dish": "rice", "bbox": [0, 0, 8, 8]}]} for i in ("a", "b")]
    near, out = routes.ExampleNamer(colour, {"rice": [RED]}), tmp_path / "o/x.jsonl"
    run(cards[:1], tmp_path, out, {"fold": None, "t": 1}, task="naming", namer=near)
    run(cards, tmp_path, out, {"fold": None, "t": 1}, task="naming", namer=near)
    assert [json.loads(line)["image_id"] for line in out.open()] == ["a", "b"]
    with pytest.raises(SystemExit):
        run(cards, tmp_path, out, {"fold": None, "t": 2}, task="naming", namer=near)


def folds_fixture():
    item = lambda d, x: {"dish": d, "bbox": [x, 0, x + 10, 10]}
    return {"folds": [{"hidden": ["cake"]}, {"hidden": ["soup"]}],
            "test": [{"image_id": "1", "block": 0, "items": [item("rice", 0), item("cake", 20)]}, {"image_id": "2", "block": 1, "items": [item("soup", 0)]}]}


def test_score_separates_hidden_from_other():
    naming = [{"image_id": "1", "names": ["rice", "rice"]}, {"image_id": "2", "names": ["soup"]}]
    full = [{"image_id": "1", "items": [{"dish": "rice", "bbox": [0, 0, 10, 10]}]}, {"image_id": "2", "items": [{"dish": "soup", "bbox": [50, 0, 60, 10]}]}]
    s = score(folds_fixture(), naming, full)
    assert s["naming_accuracy"]["hidden"]["per_dish"] == {"cake": [0.0, 1], "soup": [1.0, 1]}
    assert s["naming_accuracy"]["other"]["n"] == 3 and s["naming_accuracy"]["other"]["per_dish"]["rice"] == [1.0, 1]
    assert s["found"]["hidden"]["mean"] == 0.0                # the soup box is in the wrong place
    assert s["exact_list"]["hidden"]["mean"] == 0.5           # but the bill for photo 2 is right
    assert s["right_count"]["hidden"]["mean"] == 0.5


def test_score_rejects_missing_and_mixed_lines():
    with pytest.raises(ValueError):
        score(folds_fixture(), [{"image_id": "1", "names": ["rice", "cake"]}])
    with pytest.raises(ValueError):
        score(folds_fixture(), [{"image_id": "1", "fold": 0, "names": ["rice", "cake"]}])
