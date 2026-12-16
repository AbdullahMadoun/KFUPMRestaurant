# Code and data audit, December 2026

What was wrong in the code and the v3 export, how we know, and what changed. "Measured" means
counted in `items.jsonl` or the code; "by reading" means found in the source and not yet
reproduced on a GPU. No model has been retrained since these fixes, so their effect on accuracy
is unknown.

## 1. Problems that affect the reported results

| Problem | Evidence | State |
|---|---|---|
| Two split functions disagree. Both use seed 420, but the Stage-1 trainer and the joint dataset assign images differently. | Measured: 548 of the 684 images Stage 1 holds out are training images in the joint split. | **Open.** Needs one frozen split file. |
| Reference photos overlap the joint evaluation sets. | Measured: 75 of 285 images that supply classifier references are in the joint dev or test set. | **Open.** Same split file. |
| Neighbouring video frames fall on both sides of the split. | Measured: 109 of 342 Stage-1 test images are within 5 frame numbers of a training image. Close numbers suggest, but do not prove, the same tray. | **Open.** Needs an image-similarity check. |
| The headline metric (dish-correct: predicted and true dish lists are identical) had no code. | By reading: no implementation found. The 86.4% and 39.4% figures have no logs in the repository. | Metric added in `metrics.py`, with an interval that resamples groups of related frames. **The figures remain unverified.** |
| Text descriptors used in training were just the class name. | Measured: `description` equals the class name in all 4,938 items. The visual text is in `vlm_description`. | Fixed in `stage1_kcfd/dataset.py`. |
| Boxes were written in a different pixel frame from the image the model saw. | Measured: 3,060 of 4,938 masks are 1024x1024; the processor shrinks those to 980x980, an error of about 4.5% in coordinates. | Fixed in `stage1_kcfd/frame.py`. |
| **The v3 labels are missing visible dishes.** Detections that did not survive clustering were deleted, but their photos stayed. | Measured: item numbering has gaps in 821 of 3,702 photos (at least 958 removed detections). 623 of the 2,625 "one-item" photos are among them. In 24 such photos drawn at random, all 24 show food beyond the label, one arguably garnish. In 24 one-item photos without a gap, 2 clearly miss a dish. Looked at by one AI reader, and only among the 1,105 photos downloaded so far. The photo sheets are not in the repository. | **Open.** Do not train or score counts on v3 as it is. The draft says v3.2 kept only fully labelled photos, but we do not have v3.2 and cannot check. |
| Test labels come from a model, not a person. | By design: boxes from Qwen2.5-VL-72B, names from clusters a person named. | **Open.** Needs a human-checked test set. |

## 2. Training and inference bugs

| Problem | Effect | State |
|---|---|---|
| Trainable vision weights kept in bfloat16. | Updates smaller than the format's spacing round away. | Fixed: trainable weights in float32, forward pass in bfloat16. |
| LoRA name list also matched vision layers. | Those layers got adapters and direct training together. | Fixed: language model only. |
| No way to resume a run. | An interrupted run had to restart. | Fixed: `--resume-from` continues, `--init-from` starts a new run from old weights. |
| Short last accumulation window divided by the full window. | The last update of each epoch was too small. | Fixed. |
| Generation ran with the cache off. | Slow evaluation, same output. | Fixed. |
| JSON in a code fence scored as "no detections". | Can understate an untuned baseline. | Fixed: boxes count, still flagged as not strictly valid. |
| A broad `except` hid image-processing failures. | Silent change of preprocessing. | Removed. |
| Batched generation padded on the right. | Wrong continuations for shorter prompts. | Fixed in `stage1_qwen.py`. |
| Loading an adapter stacked it on an existing one. | Wrong weights at inference. | Fixed. |
| A class with no price cost 0. | A wrong bill with no warning. | Fixed: error when a price table is loaded. |
| A class with no reference photos got an all-zero vector. | It could never be predicted. | Fixed: error. Five display names also missed their folder under the old naming rule. |
| The batch-size probe ignored optimizer memory and reported 1 even when nothing fitted. | Could pick a size that runs out of memory. | Fixed. |

## 3. Missing pieces

- `pipeline.py` has no command-line entry point, so the run command in the README does nothing.
- The 7B Stage-1 model is not connected to the end-to-end pipeline, which still builds the older 3B system.
- The count loss described in the draft was never written. Training used cross-entropy only.
- Not found: the 7B weights, dataset v3.2 (used by the draft), the `pipeline_v2` labelling code, and the raw photos (`selected_5k`).
- `DATASET.md` differs from the files: it gives images as at most 1024 pixels wide (many are about 1500) and calls `description` visual text.

## 4. Tests

`src/tahamajanet/tests/test_fixes.py` covers the fixes above that run without a GPU or model
weights. Left padding, adapter loading and real training still need a GPU check.

## Full-dataset checks, 16 December 2026 (v3, sha256 `6473cdab…bfd28`)

**Privacy, blocks any release.** Two photos show private information (their ids are kept
outside this repository). Remove them, their crops and masks, and the matching raw frames. They were found by chance, so every photo needs a privacy check.

**Repeated plates.** Photos are video frames, and the same plate often appears in several
(photo sheet not in the repository). Photos more than about 50 frames apart look no more alike than unrelated ones.

| Split | Test photos | Training photo within 5 frames | Within 100 frames | Within 100 frames and very similar (> 0.85) |
|---|---|---|---|---|
| Old Stage 1 | 342 | 109 | 325 | 130 |
| Old joint | 370 | 147 | 366 | 152 |
| New grouped | 742 | 0 | 0 | 0 |

Similarity is correlation of 32x32 thumbnails inside the plate circle; bowls of soup score high without being
the same bowl, so the last column is an indicator, not a count of repeats. The 20 most similar test/training
pairs in the new split (soups, lentils, hummus and sauced dishes left out) were viewed: none is the same plate.

**New split:** `splits/v3_61ac038c_grouped.json`, made by `make_grouped_split.py`: 2,588 train, 372 dev,
742 test. Both loaders accept it through `splits_path`, and reject it with an error if it does not fit; they
used to rebuild and overwrite a split file that did not match the run's seed or ratios. Limits:
- It uses v3's incomplete labels. Remake it once labels are corrected, before any reported result.
- `almarai_butter_packet` is in train only. Several other classes have 1-4 test items.
- 80 of the 285 shipped reference photos fall in dev or test. Use `train_reference_sample_ids` from the split
  file instead. Their order (`centrality_rank`) was computed on all photos, so recompute it on train.

**Box scale.** The manifest says boxes are in source-image pixels. They are in the mask's pixels, longest side
at most 1024. This matters for 2,408 photos and 3,522 of 4,938 items. The 7B trainer already handled it. The
joint code did not: in 300 random photos its box and mask were in the right place for 36% of items, now 100%
(384 items). Joint-model results trained on v3 with the old code should not be used.

**Missing labels, repeated on the full set.** One-item photos, random samples:
- 24 of the 623 with a numbering gap: 23 miss a dish; the other misses only a lemon slice.
- 24 of the 2,002 without a gap: 5 miss a dish (6, 7, 10, 22, 24), lemon not counted. With the earlier sample,
  7 of 48.

One pass by an AI reader, not a measured error rate.
