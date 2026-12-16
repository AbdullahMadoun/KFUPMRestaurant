"""Regression tests for bugs found in the December 2026 audit (docs/CODE_AUDIT.md)."""
from __future__ import annotations

import json
import re

import pytest
import torch
from PIL import Image

from metrics import bootstrap_mean, tray_metrics
from stage1_kcfd import dataset as s1_dataset
from stage1_kcfd.config import Stage1Config
from stage1_kcfd.frame import model_frame_size, to_model_frame
from stage1_kcfd.model import ModelConfig, prepare_for_training
from stage1_kcfd.schema import parse_prediction
from stage1_kcfd.trainer import Stage1Trainer, TrainingConfig, accumulation_window


@pytest.mark.parametrize("size", [(1024, 1024), (1508, 1508), (864, 864), (658, 658), (1024, 768)])
def test_frame_is_fixed_point_of_processor_resize(size):
    once = model_frame_size(*size)
    assert once[0] % 28 == 0 and once[1] % 28 == 0
    assert once[0] * once[1] <= 1280 * 28 * 28
    assert model_frame_size(*once) == once      # the processor will not resize again


def _export(tmp_path):
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
    Image.new("RGB", (1508, 1508)).save(tmp_path / "images/a.jpg")
    Image.new("L", (1024, 1024)).save(tmp_path / "masks/a.png")
    row = {
        "src_image_id": "a", "src_item_index": 0, "image_path": "images/a.jpg", "mask_path": "masks/a.png",
        "bbox": [0, 0, 1024, 512], "name": "rice", "description": "rice", "class_slug": "rice",
        "vlm_description": "golden yellow rice grains slightly clumped", "is_reference": False,
    }
    (tmp_path / "items.jsonl").write_text(json.dumps(row) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"version": "v3", "content_hash_sha8": "x"}))


def test_boxes_follow_image_and_descriptor_is_visual(tmp_path):
    _export(tmp_path)
    example = s1_dataset.Stage1KCFDDataset(Stage1Config(export_root=tmp_path, reference_policy="exclude"))[0]
    assert example["image"].size == (980, 980)
    item = example["target"]["items"][0]
    assert item["bbox"] == [0, 0, 980, 490]
    assert item["descriptor"].startswith("golden")


def test_fenced_output_keeps_its_boxes_but_is_not_strictly_valid():
    body = '{"items":[{"name":"rice","bbox":[1,2,3,4],"descriptor":"yellow"}]}'
    assert parse_prediction(body)[0] is True
    valid, target, _ = parse_prediction(f"```json\n{body}\n```")
    assert valid is False and len(target.items) == 1
    assert parse_prediction("no food here")[1].items == []


def test_lora_targets_skip_vision():
    pattern = ModelConfig().lora_target_modules
    assert re.fullmatch(pattern, "model.language_model.layers.0.mlp.gate_proj")
    assert re.fullmatch(pattern, "model.layers.3.self_attn.q_proj")
    assert not re.fullmatch(pattern, "visual.blocks.0.mlp.gate_proj")
    assert not re.fullmatch(pattern, "model.visual.blocks.0.mlp.up_proj")


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(2, 2)
        self.lm = torch.nn.Linear(2, 2)
        self.config = type("C", (), {"use_cache": True})()

    def forward(self, x):
        return type("O", (), {"loss": self.lm(self.visual(x)).pow(2).mean()})()


def test_trainable_weights_are_float32():
    model = Tiny().to(torch.bfloat16)
    model.lm.requires_grad_(False)
    prepare_for_training(model, ModelConfig(gradient_checkpointing=False))
    assert model.visual.weight.dtype is torch.float32 and model.visual.weight.requires_grad
    assert model.lm.weight.dtype is torch.bfloat16


def test_batch_probe_counts_optimizer_and_keeps_weights(monkeypatch):
    from stage1_kcfd import probe_batch_size as probe
    model, calls = Tiny(), []
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def loss(model, batch, device):
        calls.append(1)
        return model(batch).loss
    monkeypatch.setattr(probe, "forward_ce_loss", loss)
    assert probe._try_batch(model, [torch.ones(2)] * 2, torch.stack, 2)["ok"]
    assert len(calls) == 2
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


def test_small_updates_are_lost_in_bfloat16():
    weight = torch.tensor(0.03, dtype=torch.bfloat16)
    assert weight - 5e-5 == weight                   # why the float32 cast matters
    assert weight.float() - 5e-5 != weight.float()


def test_last_accumulation_window():
    assert [accumulation_window(s, 10, 4) for s in range(1, 11)] == [4] * 8 + [2] * 2


def _trainer(tmp_path, name, epochs, resume=None, model=None):
    data = [{"x": torch.full((2,), float(i))} for i in range(5)]
    evaluator = type("E", (), {"evaluate": lambda self, *a, **k: {"exact_count_accuracy": 0.5}})()
    trainer = Stage1Trainer(
        model=model, processor=None, train_dataset=data, val_dataset=data[:1],
        collator=lambda rows: {"x": torch.stack([r["x"] for r in rows])},
        config=TrainingConfig(epochs=epochs, gradient_accumulation_steps=2, warmup_steps=0, num_workers=0,
                              visualize_every_epochs=0, output_dir=str(tmp_path), run_name=name, resume_from=resume),
        evaluator=evaluator,
    )
    def save(checkpoint, metrics):
        path = trainer.run_dir / "checkpoints" / checkpoint
        path.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path / "w.pt")
    trainer._save_checkpoint = save
    return trainer


def test_resume_matches_uninterrupted_run(tmp_path):
    torch.manual_seed(0)
    start = {k: v.clone() for k, v in Tiny().state_dict().items()}

    def fresh(state):
        model = Tiny()
        model.load_state_dict(state)
        return model

    whole = fresh(start)
    torch.manual_seed(1)
    trainer = _trainer(tmp_path, "whole", 4, model=whole)
    # Stop a second run by copying the state the first one had after epoch 2.
    original, saved = trainer._save_state, {}

    def spy(optimizer, scheduler, epoch, step, best):
        original(optimizer, scheduler, epoch, step, best)
        if epoch == 2:
            saved["state"] = (trainer.run_dir / "checkpoints/training_state.pt").read_bytes()
    trainer._save_state = spy
    trainer.train()

    cut = tmp_path / "cut" / "checkpoints"
    (cut / "epoch_002").mkdir(parents=True)
    (cut / "training_state.pt").write_bytes(saved["state"])
    resumed = fresh(torch.load(tmp_path / "whole/checkpoints/epoch_002/w.pt"))
    torch.manual_seed(99)
    _trainer(tmp_path, "cut", 4, resume=str(cut / "epoch_002"), model=resumed).train()
    for key, value in whole.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key]), key

    with pytest.raises(ValueError, match="latest epoch"):
        _trainer(tmp_path, "cut", 5, resume=str(cut / "epoch_001"), model=resumed).train()


def test_tray_metrics_and_grouped_interval():
    scores = tray_metrics([["rice", "soup"], ["rice"], ["rice", "rice"]], [["soup", "rice"], ["soup"], ["rice"]])
    assert scores["dish_correct"] == [1.0, 0.0, 0.0]
    assert scores["count_exact"] == [1.0, 1.0, 0.0]
    values = [1.0] * 10 + [0.0] * 10
    mean, low, high = bootstrap_mean(values)
    _, glow, ghigh = bootstrap_mean(values, [i // 5 for i in range(20)])
    assert mean == 0.5 and low < 0.5 < high
    assert ghigh - glow > high - low                 # correlated frames give a wider interval


def test_unknown_class_is_not_free():
    pipeline = pytest.importorskip("pipeline")
    prices = pipeline.PriceLookup({"rice": 5.0})
    assert prices.get_price("rice") == 5.0
    with pytest.raises(KeyError):
        prices.get_price("soup")


def test_every_export_class_finds_its_reference_folder(tmp_path):
    vdb = pytest.importorskip("stage3_vector_db")
    names = {"soda can (top view)": "soda_can_top_view", "asidah / Saudi porridge": "asidah_saudi_porridge",
             "hummus (cling-wrapped)": "hummus_cling_wrapped"}
    for name, slug in names.items():
        assert vdb.slugify(name) == slug
        (tmp_path / "reference" / slug).mkdir(parents=True)
        (tmp_path / "reference" / slug / "ref_000.jpg").write_bytes(b"")
    db = vdb.FoodVectorDB.__new__(vdb.FoodVectorDB)
    torch.nn.Module.__init__(db)
    db.reference_root, db.class_names = tmp_path / "reference", list(names)
    assert all(db._list_reference_images().values())
    db.class_names = [*names, "new dish"]
    with pytest.raises(FileNotFoundError, match="new dish"):
        db._list_reference_images()


def test_frozen_split_is_used_or_rejected_but_never_rewritten(tmp_path):
    import pytest
    from stage1_kcfd.frozen_split import load_frozen_split

    path = tmp_path / "split.json"
    assert load_frozen_split(path, dataset_hash="h", image_ids=["a"]) is None
    path.write_text(json.dumps({"frozen": True, "dataset_hash": "h", "split_mapping": {"a": "test", "b": "train"}}))
    before = path.read_bytes()
    assert load_frozen_split(path, dataset_hash="h", image_ids=["a"]) == {"a": "test", "b": "train"}
    with pytest.raises(ValueError, match="dataset"):
        load_frozen_split(path, dataset_hash="other", image_ids=["a"])
    with pytest.raises(ValueError, match="no split"):
        load_frozen_split(path, dataset_hash="h", image_ids=["a", "c"])
    assert path.read_bytes() == before


def test_blocks_keep_neighbouring_frames_together():
    from make_grouped_split import make_blocks

    ids = [f"frame_frame_{n:06d}_00" for n in (500, 10, 110, 211)]
    assert [len(b) for b in make_blocks(ids, gap=100)] == [2, 1, 1]
