# Literature review and plan

16 December 2026. Covers 56 papers in four themes. Each has a note in `literature/notes/`, and each
theme has a synthesis. Papers marked † were also read by the main session (all or most of the
text, some supplements excluded); the other numbers come from the readers' notes.
"Proposal" marks our own reasoning, not a published result.

## 1. The paper we can defend

**Proposal.** *A Saudi cafeteria food dataset with measured label error, and a study of what happens
when models are trained on its machine-made labels.*

In the papers we read, we found none that measures how wrong its model-made food labels are, trains
on them, and then scores the result against independent human labels by exact item list. Write "we
found none", not "first". One Saudi food preprint (preprints.org 202610.2117) blocked access and must
be read by hand before we claim anything.

### What is already done

| Idea in our draft | Earlier work |
|---|---|
| Dish-Correct (the whole list is right) | Checkout accuracy, cAcc, in RPC † https://arxiv.org/abs/1901.07249 |
| Find the dish, then name it by its nearest reference photo | Buffet trays, 2019 † https://arxiv.org/abs/1903.00858 |
| Billing a tray from one photo | https://arxiv.org/abs/1711.05128 |
| A model drafts labels, people correct them | https://arxiv.org/abs/2106.14977 |
| Tuning improves boxes but adds duplicates | Falcon Perception-HD † https://arxiv.org/abs/2608.18881 |

## 2. What the literature says about our three questions

### Is a VLM better on dishes it was not trained on?
Open, and tuning can remove the advantage.
- With every class name in the prompt, Grounding DINO scored 16.8 mAP and Qwen3-VL-8B 11.4
  (https://arxiv.org/abs/2603.23455). Dish names were not tested.
- Full tuning of Qwen2.5-VL-7B on half the classes took accuracy on the other half from 70.5% to
  37.0%. LoRA kept 70.4% but learned nothing on the trained half (68.9% to 68.3%). This was naming
  whole images, not finding boxes (DiVE-k † https://arxiv.org/abs/2511.18305).
- In a tuned OWLv2 detector, names were lost before boxes: AP on other classes fell from 55.64 to
  7.17, while the share of objects still boxed fell from 97.96% to 78.00%
  († https://arxiv.org/abs/2609.36426).
- The strongest rival is simple: 1 to 3 photos per new dish and nearest neighbour.

In our pipeline DINOv2 gives the name, not the VLM. So "finds an unseen dish" and "names an unseen
dish" must be scored separately.

### What goes wrong when training on machine-made labels?
- Missing objects are the main label error in four standard detection sets, and new labels changed
  which model won on KITTI, though labelling rules also changed
  († https://arxiv.org/abs/2609.21822).
- An unadapted SAM 3 teacher gave a worse student than self-training (32.74 against 37.92 AP).
  Adapting it on a small human-labelled set gave 48.89. One dataset, one seed
  († https://arxiv.org/abs/2611.31604).
- Our teacher, student and test labels all trace back to Qwen2.5-VL. A shared mistake would look
  like a correct answer.

### Does each stage earn its place?
- **Mask:** cropping to the object usually did as well as or better than erasing the background
  († https://arxiv.org/abs/2411.15933). Plates with several dishes were not tested.
- **Names:** for rare classes, a head started from class means and corrected for class frequency is
  the best-supported option (https://arxiv.org/abs/2309.10019). Not tested on frozen DINOv2 food features.

## 3. What our own data shows
Details and evidence: `CODE_AUDIT.md`.
1. v3 labels miss visible dishes. At least 821 of 3,702 photos had detections removed.
2. Train and test overlap across stages: 548 of 684 Stage-1 held-out photos are training photos in
   the joint split. The same plate also appears in several frames: 325 of 342 Stage-1 test photos have a
   training photo within 100 frames. A grouped split now removes this.
3. Only 141 photos have 3 or more labelled items, and 6 of 32 classes have fewer than 10 items.
4. Almost all photos viewed are centred on one plate or bowl, cut out in a circle. A few also show a
   neighbouring dish or bottle.
5. The draft's "28.6%" for 3+ items is 2 of 7 photos (95% interval 8% to 64%).

## 4. Proposed annotation pipeline
1. **Write the billing rules first.** Is lemon on fish an item? Are grilled vegetables beside kofta? Two
   kinds of rice? Without rules, a disagreement cannot be called an error.
2. **Propose with unlike models:** a VLM, SAM 3 with coarse and exact names, and one open-vocabulary
   detector. Keep every raw output.
3. **Merge** overlapping boxes, but never delete an item silently. An item without a class becomes
   `unknown`, and its photo is marked incomplete.
4. **Check two things separately:** is this the right dish, and is anything missing?
5. **Send to a person** all disagreements, all `unknown` items, and a random 5-10% of the agreed
   photos, because models can be wrong together.
6. **Record for every item** who or what proposed it, who checked it, and how long that took.
7. **Adapt the teacher** on the human-corrected training photos, then relabel the rest.

## 5. Proposed experiments, in order

| Step | Question | Needs |
|---|---|---|
| 0. Human test set | How wrong are the v3 labels? | About 400 photos, labelled without seeing machine output; two people on 100 of them |
| 1. One frozen split | How much did leakage help? | Built (`splits/`); remake after labels are corrected |
| 2. Cheap comparison | Which naming method, and does the mask help? | Cached features only, no training: nearest photo, class mean, corrected head; crop against masked crop |
| 3. Label study | Which labels train a better model? | Same photos with raw, cross-checked and human-fixed labels; the VLM and a closed-set detector; 3 seeds |
| 4. Copied errors | Does the student repeat the teacher's exact mistakes? | Output of step 3 on the human test set |
| 5. Unseen dishes | Does the VLM earn its place? | Hold out about 8 classes, 3 or more splits; before tuning, LoRA, full tuning, open-vocabulary detector, nearest photo with 1-3 examples |
| 6. Over-counting | Are extra items duplicates, wrong regions, or real dishes the labels missed? | Human test set; then overlap removal; reinforcement learning only if a real problem remains |

Report exact-list accuracy (credited to RPC), missed and extra items per photo, results by item
count, and intervals over groups of related photos.

**Step 0 comes first.** Without it, steps 3 to 6 would compare models using labels we know are incomplete.

## 6. Decisions for the authors
0. **Before any release:** check every photo for people and private information (see the audit).
1. Who can label the test set, and can at least two people do it?
2. Should the paper cover single plates, or will new whole-tray photos be collected?
3. Does the cafeteria permit a public release, and can it share till receipts or daily menus?
4. Can v3.2, the 7B weights and the raw photos be recovered?

## 7. Not read
- Saudi food preprint, preprints.org 202610.2117 (blocked access). **Read before claiming novelty.**
- UNIMIB2016 original, https://doi.org/10.1109/JBHI.2016.2636441 (no open copy found).
- DINOv2 on food, https://doi.org/10.1016/j.iswa.2026.200632 (blocked access).
- Supplement of 2609.36426, and newer RPC methods. Full lists are in each synthesis.

## 8. Fast track, added 16 December 2026

**The design choice in this section is superseded by section 9: it is open, not decided.**

Six more papers were found and their main text read by the main session (appendices not read).

**Goal used here:** publish the dataset with measured label error and a better annotation pipeline, and study
training on its labels. Model target: one photo in, the exact list of dishes out, with new dishes added from a
few photos. Main score: exact-list accuracy on human labels, on the grouped split.

| Paper | Verdict | Evidence | Limit for us |
|---|---|---|---|
| RF-DETR, https://arxiv.org/abs/2511.09554 | **Use** as detector | Mean over 100 small datasets: medium model 61.7 AP at 4.6 ms; tuned Grounding DINO 62.3 at about 310 ms | Closed vocabulary; not compared with Qwen; latencies use different runtimes |
| Label spreading, https://arxiv.org/abs/2610.29788 | **Use** for labelling | Trained on labels made from 1% human-labelled COCO: 40.5 AP against 40.9 with all labels | Failed on KITTI (RT-DETR 34.5 against 73.5 at 10%, original labels). Plain Grounding DINO labels already gave 40.1 on COCO |
| Conformal Labeling, https://arxiv.org/abs/2510.14581 | **Use** to accept names | Keeps the expected share of wrong accepted labels under a chosen limit; ImageNet 9.98% at a 10% limit, 73% of labels accepted | Says nothing about missing dishes. Needs random, independent human-checked samples; repeated plates break that |
| MINDI, https://arxiv.org/abs/2612.06304 | Not now | Better object separation, but class quality fell on rarer classes (18.8 to 15.9) | Code not released. Its table does show DINOv3-B above DINOv2-B with class prototypes on all six sets |
| Indian platters, https://doi.org/10.3389/fcomp.2026.1753764 | Cite, do not copy | Trains on single dishes, applied to platters | 50 platter photos, no labels, so no multi-dish score |
| Example-based detection, https://arxiv.org/abs/2605.04501 | Reject | One worked example | No measurements |

**Correction to section 4.** Adding two more open-vocabulary detectors did not raise recall on COCO (61.4 to
61.5) and lowered precision (84.9 to 82.7) in 2610.29788. So start with one proposer, and add another only if it
finds dishes the first one missed on our human-labelled photos.

**Proposed design (our reasoning, untested).** RF-DETR finds each food item. A frozen DINO encoder names it from
class examples. Below a confidence limit it becomes `unknown` and goes to a person. The VLM moves to labelling
and stays as the comparison for unseen dishes. Masks stay only if they help naming.

**Two traps.**
- An unlabelled dish is taught to a detector as background. Repair missing labels before training it.
- v3 names came from clusters of DINOv2/SigLIP features, so v3 labels favour DINOv2. Compare encoders on human labels.

**Order, with stop rules.**
1. Human labels on 400 test photos, then up to all 742 if results are close.
2. Naming comparison on frozen features. Keep the simplest method unless another is clearly better.
3. Human check of a random set of training plates; spread labels; accept names by the conformal rule; a person
   checks for missing dishes.
4. Train RF-DETR and the 7B VLM on the same repaired labels, 3 seeds. If RF-DETR is at least as good on exact
   lists, it becomes the main model.
5. Hold out dishes: RF-DETR plus few-photo naming against the VLM before and after tuning. If RF-DETR misses
   unseen dishes, keep the VLM or an open-vocabulary detector for finding them.

**Rule for "better":** compare two models on the same photos, resample whole frame blocks, and count a gain only
if the 95% interval of the difference is above zero. Tune on dev, never on test.

## 9. OPEN DECISION: how to work in a new restaurant without retraining

**Requirement (from the authors, 16 December 2026):** the system must work in a real restaurant, including one it
has not seen and dishes it was not trained on, with no retraining. The authors report that RF-DETR and similar
detectors did not generalise well in their experiments. No RF-DETR run is recorded in this repo.

**Allowed at a new restaurant:** its menu (dish names) and 0, 1 or 3 photos per dish. No weight updates.

| Route | Finds food with | Names it with | Main risk |
|---|---|---|---|
| A. Photos | A general finder, not tied to dish names (for example SAM 3 asked for "food") | Nearest example photo, frozen DINO | Someone must photograph each dish; look-alikes |
| B. Menu | VLM given the menu | The same VLM | Local dish names; over-counting; tuning may damage unseen dishes |
| A+B | As A | DINO shortlists dishes, VLM picks from the shortlist | Slower; two models to maintain |
| Reference | Detector trained on our dishes (RF-DETR) | Its own classes | Cannot name a new dish at all |

**Evidence so far**
- For the authors' concern: in ECAD (https://arxiv.org/abs/2608.06841), plain RF-DETR trained on 1,000 everyday
  photos with one "object" class scored 23.9 AP on drawings, paintings and bad weather. PF-RPN, a general finder
  trained on more data, scored 42.9. Not food, and not equal training data.
- In that same test RF-DETR still covered many objects (77.0 recall at 100 boxes, against 82.4). So ranking the
  boxes may be the weak part, not finding them.
- Our handoff note: YOLO-World with no tuning 0.326 F1, tuned Qwen-3B 0.638. This compares untuned with tuned, on
  dishes Qwen had trained on. It says nothing about new dishes or new restaurants.
- Matching a photo to any restaurant's menu without retraining was proposed in 2018
  (https://doi.org/10.1007/978-3-030-11024-6_45). It beat a random guess by 15 points of ranking loss. It held out
  dishes, not restaurants. We cannot claim the idea as new.
- No paper we read compares routes A and B on food.

**Tests**
1. *New dish, same restaurant.* Hold out whole dishes, 3 or more sets. Remove every training photo that shows one.
2. *New restaurant.* **Not possible with our data: v3 comes from one food service.** Needs photos from a second
   place. Public canteen sets (FLIC, UNIMIB2016) may help test finding, after checking access and licence.
3. Every route gets the same menu and the same example photos. Report finding, naming and exact lists separately.
4. Start with untuned models. Then tune once on our dishes and repeat, to see whether tuning helps or harms new ones.

**Decide when** tests 1 and 2 are both done. Choose by exact lists on new dishes and at the new restaurant, then by
setup effort, then by speed. If A and B are close, prefer the one needing less work from the restaurant.

**Class imbalance in v3** (4,938 items, 32 classes; AI boxes, clusters named by a person)
- Rice has 1,521 items, the butter packet 3. Three classes hold half of all items. Seven classes have under 10 items.
- Report the average over classes beside the overall score, or rice decides the result.
- Hold out only dishes with at least 20 items (23 classes qualify). Rarer ones give no usable score.
- Imbalance matters less for route A, which keeps the same number of example photos per dish. It can still bias
  any part we tune.
- Missing labels are a separate problem, and balancing the classes does not fix them.

**Authors' answers, 16 December 2026**
- The Drive set (v3, 32 classes) is the human-AI dataset.
- No photos from a second restaurant for now. So the paper may claim results on *new dishes*, not on *new
  restaurants*. The new-restaurant test stays open, and the decision rule above becomes provisional: choose on
  test 1 alone and say so.
- The earlier RF-DETR results are not available. The authors' report is enough to keep the design open. The paper
  cannot cite it as a result, so RF-DETR is run again as a comparison on the same split and test set.

**Human test set:** `splits/human_test_sample_v1.json`, 400 of the 742 test photos, labelled with
`tools/label_lists/` (local page, machine labels hidden). It holds all 29 usable photos with 3+ machine labels,
150 with two and 221 with one. Use each photo's `weight` for scores over the whole test split. Machine counts miss
dishes, so the true number of dishes per photo is known only after labelling.

**Label status, updated 16 December 2026 (replaces the 400-photo labelling plan above)**
- The authors state that the AI labels were reviewed and checked by people. The paper draft describes this review at
  cluster level, not per photo (`paper/sections/08_discussion.tex`). Describe the set as "AI-labelled,
  human-reviewed", and state the level of review.
- No relabelling of the dataset. The 400-photo labelling is on hold.
- The missing-dish counts in this document are for v3. The draft says v3.2 removes photos with discarded detections,
  so they must not be quoted for v3.2. Get v3.2 (`v3.2_2026-04-27_c99ee47f`), then repeat the checks and the split.
- A check of about 100 test photos by a person is proposed, only to report the remaining label error.

**New-dish test built, 16 December 2026** (`src/tahamajanet/newdish/`, `splits/v3_61ac038c_newdish.json`)
- 18 dishes are hidden in three groups of six. This corrects "23 dishes qualify" above: the rule now also needs 8
  clean test items from 4 separate moments. Rice is never hidden (about 40% of clean training photos show it).
- 559 test, 281 dev and 1,380 / 1,414 / 1,587 training photos per group. Photos with numbering gaps are left out, so
  the main missing-label problem does not affect this test. A dropped *last* item leaves no gap and can remain.
- Routes: `photos` (SAM 3 asked for "food" + nearest example), `menu` (VLM reads the photo with the menu), `both`
  (examples shortlist five, VLM picks). Same menu and same random example crops for all.
- Two tasks: `naming` (true boxes given) and `full` (photo only). Scores: naming, found, right count, exact list.
- An untuned model runs once. Only a tuned model needs one run per group.
- Tested with small stand-ins only. Not yet run with the real SAM 3, DINO or Qwen weights.
- The files are tied to v3. For v3.2, rerun `make_grouped_split.py` and `newdish.make_folds`; the code is unchanged.
- Known bias: v3 names came from DINOv2/SigLIP groups, which may favour DINOv2 in naming. Report a second encoder.
- Example photos were checked by eye. Rejected ones are listed under `bad_examples` in the split file: a water bottle
  and a green bottle labelled orange juice, juice labelled water bottle, a "water bottle" crop that is mostly plate,
  and koftas mixed with another dish. So some names in v3 are wrong too, at least in rare classes. Orange juice is
  left with two examples, both of the same bottle.
- Examples and test items are both plain box crops. The exported `crops/` have a black background and are not used.
