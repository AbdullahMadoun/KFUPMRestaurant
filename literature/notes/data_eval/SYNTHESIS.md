# data_eval: machine-made labels, how to check them, and how to test honestly

Fifteen papers read in full. Plain text = what a paper shows. **[I]** = my inference for TahamajaNet. Sample sizes are my own calculations.

## 1. Short answers
**How many test trays must a human relabel?** About **400**, drawn at random within groups and labelled without seeing machine output **[I]**. About **600-900** if we want to separate two models that are 5 points apart. Details in section 4.

**How to split camera frames?** By visit (camera + time gap), then merge visits whose images nearly match, then give each whole group to one split. Keep the last days, or another site, as a second test **[I]**, from 2511.13944, 1902.00423, 2410.23312.

**Cheapest reliable way to get more multi-item and rare trays?** First repair missed items in trays we already have. Then pick crowded or rare trays from unlabelled camera frames, and photograph staged trays for the rare dishes. Use copy-paste of human-checked masks plus oversampling for TRAINING only. Generated images come last **[I]**. No paper here tests counts or whole-tray correctness, so each step needs our own test.

## 2. Where the papers agree
1. **Missing objects are the main label error in detection sets.** COCO misses 13.1%, KITTI 41.5% (2609.21822). COCONut finds about 0.8 of bananas, carrots and apples missing from COCO-val (2404.08639). SAM 3 adds a separate "is anything missing?" check, and most of its food gain from AI checking comes with that step (56.1 to 67.6; note in `../segment_classify/2511.16719.md`).
2. **A model scores best on labels made like its training labels.** KITTI: -36 to -44 AP on old test labels, +28 to +34 on validated ones, for the same change of training labels (2609.21822, Table 48). COCONut Table 6 shows the same reversal. ImageNet models beat an unbiased oracle by copying labelling habits (2006.07159).
3. **Test labels deserve the human money first** (2103.14749, Sec. 7).
4. **Suggestions pull people along.** +7 points for food and +17 for kitchen objects in COCO when the proposed class is shown (2609.21822, B.6). Reviewers caught only 31% of rule-type errors (2509.08514).
5. **Adapting the teacher on a few human labels matters most.** Zero-shot SAM 3 labels trained a worse student than self-training did; after adapting on 5% human labels the student gained 16 AP (2611.31604, Table 3).

## 3. Where they conflict, and why
| Question | One side | Other side | Likely reason |
|---|---|---|---|
| Do machine labels help training? | Large gain, 45.7 to 51.6 (2611.31604); near human on VOC/COCO (2506.02359) | +0.1 to +0.3 PQ (2404.08639) | Start from few labels vs from a strong, fully labelled set |
| Can a student beat its teacher? | Yes with a weak teacher, 35.1 to 39.2 | No with a strong one, 58.8 to 48.0 (both 2611.31604) | Student capacity and extra human 5% |
| Low or high confidence cut? | Low: recall predicts mAP (2506.02359) | Keep >= 0.25 but do not train on < 0.5 (2611.31604) | mAP forgives extra boxes; billing will not **[I]** |
| Does cleaning change the ranking of models? | No on full sets (2103.14749; "largely stable" 2609.21822) | Yes when errors are many (KITTI; error share about 9%) | Depends on the error rate, which we do not know |
| Does pasting help rare classes? | Yes: 9.7 to 18.4 with oversampling (2012.07177); X-Paste 41.4 to 48.2 | Rare-only DiverGen 41.4 to 34.5 (both in 2607.08201) | Pasting only generated rare objects may teach artefacts |
| Is agreement between people proof of quality? | 96-98% (2404.08639) | Can be shared anchoring (2509.08514, 2609.21822) | Raters saw the same proposals |

## 4. Relabelling size
95% intervals; trays treated as independent, so take one tray per visit or bootstrap whole visits.

| Goal | Human-labelled trays |
|---|---|
| Error rate near 5%, within +-3 points | 203 |
| Error rate near 10%, within +-5 / +-3 | 138 / 384 |
| Error rate near 40%, within +-5 | 369 |
| Detect a 5-point gap between two models on the same trays (80% power), if they disagree on 10 / 20 / 30% of trays | 311 / 625 / 938 |
| Detect a 10-point gap, 20% disagreement | 154 |

**Plan [I]:** 100 one-item, 150 two-item and at least 70 trays with 3+ items, grouped by the machine count, with sampling chances recorded. Weighted back, the overall rate is known to about +-4 points. Two-item accuracy gets about +-8. For 3+ items, 70 trays give about +-11; the whole dataset has only 141, and using them all for testing would leave none for training, so add new crowded trays (target 150).

Other rules:
- Two people label 100 of the trays independently. Their agreement is the ceiling for any model.
- Every test class needs its own count in the paper. Classes with fewer than about 10 items cannot have a meaningful score.
- 2403.07008 shows how to add the machine-labelled trays to narrow the interval. It fails badly if the human part is hand-picked: coverage falls to 16-50% instead of 90%.

**What our current numbers support.** The draft test set has 479 / 110 / 7 trays with 1 / 2 / 3+ items. "28.6%" is 2 of 7, 95% interval 8-64%. Two-item 61.8%: 53-70%. The 30-image label audit cannot support an error rate of "1-2%": even zero errors in 30 allows up to about 11%. The set also includes the dev half that was used for early stopping. All of these should be restated.

## 5. Split procedure [I]
1. Visit = same camera, gap below a limit chosen by looking at 50 borderline cases.
2. Embed whole images with DINO. For each test image list its nearest training image; a person reviews from closest outward and stops after 20 "different" in a row (1902.00423). Merge groups that contain duplicates.
3. Assign whole groups, balancing rare classes and multi-item trays. Rebuild the DINO reference bank from training groups only.
4. Publish group IDs and the number of cross-split near pairs.
5. Train once on the random split and once on the grouped split; report the gap. 2410.23312 saw mAP go from .486 to .595 when 10% of test images were copied into training. Those were exact copies, so treat it as an extreme case. 2511.13944 proposes grouping but never measures the gap.

## 6. Experiments that would show the caveats of machine labels [I]
Same images, same models, at least 3 seeds, human blind test. Scores: whole tray right, count error, missed and extra items per tray. Compare with paired tests and intervals over visits.

| # | Experiment | What it would show | Precedent |
|---|---|---|---|
| **E1** | **Crossed table.** Train on {zero-shot teacher, several models + checks, adapted teacher, human-fixed} labels x test on {teacher labels, blind human labels} x model {VLM 7B, closed-set detector}. Report inflation = teacher-label score minus human-label score | Whether our current test flatters the student, and whether it changes the winner | 2609.21822 T48; 2404.08639 T6 |
| **E2** | **Copied errors.** On test trays where teacher and human differ, how often does the student repeat the teacher's exact error, fix it, or make a new one? Compare with a student trained on human labels | Inheriting vs averaging out errors | 2611.31604 T5; 2006.07159 "desktop computer" |
| **E3** | **Third labeller.** Label the test set also with a model from another family | Shared-family bias: teacher and student are both Qwen2.5-VL | 2609.21822 C.7 |
| **E4** | **Dose curve.** Replace 0 / 5 / 10 / 25 / 100% of training labels with human ones (100% only if affordable) | What each human hour buys | 2611.31604; 2404.08639 T7 |
| **E5** | **Missing vs extra.** Delete 10 / 20 / 40% of training items; separately add false ones. Repeat with the hidden items marked "ignore" | Which error type causes wrong counts | 2506.02359 T6; 2607.08201 TC |
| **E6** | **Seen vs unseen dishes.** Hold out whole classes; compare the VLM before and after fine-tuning, and SAM 3, on human labels | Whether the reason for choosing a VLM holds, and what fine-tuning costs | 2609.21822 T7 (order flips with the labels) |
| **E7** | **Reviewer bias.** 100 trays labelled with and without machine boxes, by different people | Whether "human verified" means checked or waved through | 2609.21822 B.6; fills the gap stated in 2509.08514 |
| **E8** | Random vs grouped split | Leakage | section 5 |

Minimum convincing set: **E1, E2, E6, E8**. E1 and E2 need only the 400 blind trays plus normal training runs. E1 alone does not separate copied mistakes from different labelling rules, so write the billing rules first and tag every disagreement as "mistake" or "rule".

## 7. Comparison of annotation pipelines
| Paper | Proposes | Verifies | Quality against humans | Weak point |
|---|---|---|---|---|
| ReaL 2006.07159 | 6 models chosen for 97% recall | 5 raters, Dawid-Skene | 256-image gold set | images with full agreement skipped |
| COCONut 2404.08639 | 1 box + 1 mask model, retrained | raters, then experts on 30-50% | 96-98% on 1,000 masks | missed objects not in that figure |
| SAM 3 2511.16719 (other theme's note) | captioner + SAM 3 | separate AI mask check and "anything missing?" check, people fix failures | food: AI 79.4 / 75.1%, people 76.8 / 76.7% | verifiers needed large human label sets |
| Penquitt 2609.21822 | people only, 3 passes | 2 boxes, 11 votes, experts | misses 4-12% | costly |
| Griffin 2506.02359 | 1 open-vocabulary model | none | recall and precision only | ambiguous names get nothing |
| Yang 2611.31604 | SAM 3 adapted on 5% | confidence weights | student score only | objects never proposed |
| TMI 2607.08201 | image editor | red-box VLM question | .984 / .846 precision / recall on easy swaps | generated images |
| **Ours now** | Qwen 72B + SAM 3 | cluster naming, not per image | not measured | one proposer, no missing-item check, about 400 unclustered items dropped |

## 8. The open gap
None of these papers combines (a) a food or tray dataset labelled by several models, (b) students trained on those labels, (c) a blind human test set, and (d) scores for the whole set of items on the tray. Whether someone outside this list has done so is for the food theme to check. The crossed table for set-level correctness looks like the most distinct contribution.

## 9. Ranked recommendations [I]
1. **Build the blind human test set of about 400 trays before any new training** (2103.14749, 2609.21822, 2403.07008).
2. **Regroup the split by visit; keep dev out of the test number** (1902.00423, 2410.23312).
3. **New pipeline:** Qwen 72B, SAM 3 and one more detector propose; merge; separate checks "right dish?" and "anything missing?"; disagreements go to people, plus a random 5-10% of agreed trays (2006.07159, 2511.16719, 2404.08639, 2103.14749).
4. **Adapt the teacher on about 185 human-labelled training trays before mass labelling** (2611.31604).
5. **Look at the roughly 400 dropped items:** if those dishes are visible but unlabelled, they train the model to miss food. Mark them "ignore" until fixed (2607.08201 Table C, 2611.31604).
6. **Run E1, E2, E6, E8.**
7. **More data:** choose new frames by summed uncertainty and model disagreement (2211.11612), stage rare trays, then copy-paste with human-checked masks (2012.07177). Pasting machine-labelled objects gave no gain there.
8. **Release with a datasheet** (1803.09010): teacher names and versions, per-item "human-checked" flag, visit IDs, error rates with intervals, known failures.

### If we aim for the NeurIPS Evaluations and Datasets track
From the 2026 track pages (read through a page summariser, so re-check the wording): data hosted on a lasting public site and open to reviewers at submission; a Croissant file with core and responsible-AI fields; inaccessible data can be rejected without review; the paper must say what claims the dataset supports, under which assumptions and limits. I found no rule aimed at machine-made labels. Pages: https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets , https://neurips.cc/Conferences/2026/EvaluationsDatasetsFAQ

## 10. Not read
- ObjectLab (2309.00832), Prediction-powered inference (2301.09633), active-learning reality check (2403.14800), reporting with LLM judges (2511.21140), COCO-ReM (2403.18819): not downloaded; time went to the papers above. Numbers for ObjectLab come from 2609.21822.
- SAM 3 (2511.16719): I read only Secs. 4-5, App. A.4 and part of App. D. The full reading and note are in the segment_classify theme, and other SAM 3 numbers here come from that note.
- RPC (1901.07249), DPNet (1904.04978): retail checkout sets, not read here.
- Read with gaps: figures are missing from all HTML texts, so plot-only results are not quoted; the example datasheet in 1803.09010 is images only.
- NeurIPS pages: read through a summariser, not word for word.


## 11. Corrections after checking against the texts and our data (main session)
- **Dropped items:** "about 400" is the draft's figure for v3.2 (1,744 noise items, 1,344 recovered). The v3 export has at least 958 removed detections in 821 photos, and those photos were kept. See `docs/CODE_AUDIT.md`.
- **Teacher adaptation (2611.31604):** the 32.7 -> 48.9 step is one dataset (Garbage), one student size, one seed. Across six domains the full method averaged +5.9 AP over labelled-only training for YOLOv11m, and was worse than the STAC-style baseline on Xray (69.8 vs 73.3).
- **"About 185 labelled trays" is not enough as stated:** that paper sampled until every class had at least 10 labelled instances. Six of our 32 classes have fewer than 10 items in total.
- **Test labels can reverse a comparison (2609.21822, Table 7):** on KITTI, Grounding DINO went 29.2 -> 39.4 AP and RT-DETR-L 78.5 -> 27.3 when scored on the new labels. Labelling rules also changed there, and on COCO the ranking stayed largely stable.
