# VLMs as detectors: unseen classes, forgetting, and over-counting

Fifteen papers read in full text (gaps listed at the end). "Novel" or "unseen" below means **not in the tuning set**. No paper can show that a pretrained VLM never saw a class. "Inference" marks my own reading for TahamajaNet.

Terms: AP = average precision (higher is better; needs ranked boxes). F1@0.5 = balance of precision and recall when a box counts as right at overlap (IoU) 0.5. SFT = ordinary supervised fine-tuning with next-token loss. RL = reinforcement learning with a score on the whole answer. GDINO = Grounding DINO.

## 1. Short answers

**Do VLMs beat other detectors on unseen classes?** Not in general. With all class names in the prompt and AP as the score, open-vocabulary detectors win. VLMs win in two narrower cases: when only present classes are asked for, and when the name needs world knowledge (a celebrity, a logo). A dish name such as "kabsa" may be such a case. Nobody in this set tested it.

**What does small fixed-class tuning cost?** It can cost a lot, and it depends on how the model is tuned.
- Our own base model, naming whole images: full SFT took novel accuracy from 70.5 to 37.0. LoRA kept 70.4 but also learned nothing on seen classes (68.9 -> 68.3) [DiVE-k].
- An earlier 7B model, boxes, 6K annotations: SFT left novel AP flat (26.3 -> 25.7), RL raised it to 35.8 [Visual-RFT].
- A detector (OWLv2) tuned on 185 images: held-out AP 55.64 -> 7.17. Most of the loss was in naming. The boxes mostly stayed: coverage at IoU 0.5 went 97.96 -> 78.00 [Losing the name].

So the claim "a VLM handles unseen dishes better" is **open**, and tuning may remove the very ability it was chosen for.

**Why does the VLM over-count?** Next-token loss never scores the whole list. The clearest test: the same data made duplicates worse with SFT (35.1% -> 46.4% of masks) and almost removed them with RL (3.19%) [Falcon-HD]. The model also copies the number of boxes in its training labels [LMM-Det].

## 2. Where papers agree
- SFT improves boxes or recall and can lower precision (VLM-R1: 56.06 -> 53.15; Falcon-HD; Rex-Omni).
- A reward that matches boxes one-to-one and punishes extras repairs this (Rex-Omni, Falcon-HD, VLM-R1, with different models and data).
- On small data, a tuned detector is far ahead of a tuned VLM on seen classes: 33.4 against 13.2 mAP from the same 10 shots [DetPO].
- Larger models do not fix detection: Qwen2.5-VL 3B and 7B score 37.5 and 37.3 on ODinW.
- AP with every confidence set to 1.0 hides over-counting.

## 3. Where papers conflict, and why
| Conflict | Likely reason |
|---|---|
| Rex-Omni: VLM beats GDINO on LVIS (64.3 vs 47.7 F1). RF100-VL and DetPO: GDINO beats VLMs (15.7 vs 5.6 to 7.6; 16.8 vs 6.2 to 11.4 mAP) | Rex-Omni asks only for classes that are present, scores F1, and uses the small GDINO-T. The others list all classes and score AP on unusual domains |
| Qwen2.5-VL-72B on ODinW: 43.1 or 30.9 | Same model. Present classes only, or all classes |
| Novel ability after tuning: halved (DiVE-k full SFT), flat (Visual-RFT SFT, DiVE-k LoRA), raised (RL; MR-GDINO after COCO 20.7 -> 23.6) | How many weights move, how much was learned, how close the new classes are, and whether the score is on names or boxes |
| RL gains: large (Falcon-HD +21.5 F1 above 300 objects) or small (+1.5 at 0 to 2 objects) | Crowded images have more duplicates to remove. Our trays are the sparse case |
| Longer lists help (LMM-Det, Pix2Seq) or hurt (Falcon-HD, VLM-R1) | AP rewards recall. A count or a bill punishes every extra |

## 4. Comparison table
| Paper | Model and tuning data | Unseen-class result | Count or precision result | Main weakness for us |
|---|---|---|---|---|
| Losing the name 2609.36426 | OWLv2, 185 images | AP 55.64 -> 7.17; coverage@0.5 97.96 -> 78.00. Mixing back 25% of old weights restores coverage for at most 2.47 mAP | not measured | no VLM |
| DiVE-k 2511.18305 | Qwen2.5-VL-7B, half the classes | novel: full SFT 70.5 -> 37.0, LoRA 70.4, RL 78.8 | not applicable | whole images, no boxes |
| Visual-RFT 2503.01785 | Qwen2-VL-7B, 6K boxes, 65 base + 15 novel | novel AP 26.3 -> SFT 25.7, RL 35.8 | not reported | one split; present classes only |
| RF100-VL 2505.20612 | 100 datasets, 10 shots or full | zero-shot GDINO 15.7, OWLv2 13.6, Qwen2.5-VL-72B 5.6/7.6 | overlap removal and re-scoring 7.4 -> 9.8 | tests adaptation, not unseen classes after tuning |
| DetPO 2603.23455 | same 10 shots | zero-shot GDINO 16.8, SAM 3 16.3, Qwen3-VL-8B 11.4, Gemini 3 Pro 23.8 | yes/no check plus better prompt: Qwen3-VL-8B 11.4 -> 17.5 | AP only |
| MR-GDINO 2412.15979 | GDINO, datasets in sequence | unseen LVIS 20.7 -> 10.7 with plain prompt + LoRA | not reported | no VLM |
| Rex-Omni 2510.12798 | 3B VLM, very large data | LVIS F1@0.5 64.3 vs GDINO-T 47.7 | precision 70.1 -> 76.3; count error 11.7 -> 4.5 with RL | present classes only |
| VLM-R1 2504.07615 | Qwen2.5-VL-3B, RL | OVDEval: GDINO 25.30, 3B 25.46 -> 31.01 | precision SFT 53.15, RL with length factor 67.34 | RL on plain COCO names hurt OVDEval (24.48) |
| Falcon-HD 2608.18881 | 0.6B, RL on 13.5K samples | not measured | duplicates 35.1% -> 46.4% (SFT) or 3.19% (RL) | crowded scenes; 64 GPUs |
| LMM-Det 2507.18300 | 7B, COCO + Objects365 | zero-shot COCO 24.5 | writes about 7 boxes, the label average 7.3 | aims for more boxes |
| Pix2Seq 2109.10852 | 37M to 341M, COCO | none | fake "noise" items: recall 55.4 -> 61.6 | no count at a fixed threshold |
| Count is there 2607.09544 | probes, no tuning | none | asking again: Qwen3-VL-8B 79.92 -> 89.02 | a number, not boxes |
| Qwen2.5-VL 2502.13923 | vendor report | ODinW 43.1 vs GDINO 55.0 | CountBench 93.6 (72B only) | no ablation |
| Qwen3-VL 2511.21631 | vendor report | ODinW 48.6 (235B, all classes) | counting tasks in RL, no detail | tables missing in HTML |
| Beyond CNNs 2510.08589 | 1,000 images | none | none | yes/no image task, not detection |

Scores from different papers must not be compared across rows.

## 5. The open gap
None of the fifteen papers takes one small domain, tunes a VLM **and** an open-vocabulary detector on the same classes, and then tests both on held-out classes of that domain, with exact counts. That is the experiment TahamajaNet can contribute. I searched but did not do an exhaustive search, so write "we found no", not "there is no".

## 6. The seen/unseen protocol to copy
**Base: Visual-RFT Sec. 4.5** (tune on base classes with about 6K boxes, test on base and novel; our set has 4,938 items). Add three parts:
1. **From DiVE-k:** report base, novel and harmonic mean 2BN/(B+N). No novel image or name in training. Report how much was learned on base classes next to what was kept on novel ones.
2. **From Losing the name:** report box coverage without names (share of true boxes matched at IoU 0.5 and 0.7) apart from naming.
3. **From RF100-VL and Qwen3-VL:** put all class names in the prompt, present or not.

Applied to our data (inference):
- Hold out about 8 of 32 classes, in 3 to 5 random splits balanced by class size. Report the spread. Keep rice in the base set. Classes with under 10 items are too small to score alone; pool them.
- Remove every tray that contains a held-out dish from training. If it stays in with that dish unlabelled, the model is taught to ignore it.
- Remove near-duplicates across the split. Use human-checked boxes and counts in the test set, since the current labels come from a model of the same family.
- Rows: zero-shot and tuned for Qwen2.5-VL-7B (LoRA, full, RL), for GDINO, and zero-shot SAM 3. A closed-set detector (RF-DETR or YOLO) can enter only on seen classes and on coverage without names.
- Our names come from nearest-neighbour search over DINOv2 features, not from the VLM. So test two things apart: does the box stage find an unseen dish, and does the name stage place it once a few reference photos are added?
- Columns: whole-tray-correct, extra items per tray, missed items per tray, by number of items.
- Add a second public food set that no model was tuned on (the idea of MR-GDINO).

## 7. Ranked recommendations

### Over-counting
1. **Find out which error it is, first.** Split extras into duplicates (overlap with an already matched item) and wrong regions. Compare item counts in teacher labels, human labels and predictions. Also retrain with the new resize fix: `src/tahamajanet/stage1_kcfd/frame.py` states that older targets were in a different pixel frame from what the model sees. Old counts may be affected. [LMM-Det, Qwen2.5-VL]
2. **Filters that need no training.** Overlap removal, then a yes/no question per crop ("is this a separate dish?"), with the threshold set on validation trays for whole-tray accuracy. [RF100-VL, DetPO; removal gave Rex-Omni's SFT model 68.2 -> 70.1 precision]
3. **Fix the labels and add negatives.** Correct counts by hand on a subset; add questions about absent dishes; shuffle item order. [LMM-Det, Pix2Seq]
4. **Short RL after SFT** with r = -(missed + alpha * extra), matched one-to-one. The paper used alpha = 0.3 because it missed objects. Try alpha of 1 and 2 because we over-count. Keep absent-dish questions and watch false alarms. [Falcon-HD, Rex-Omni, VLM-R1] Expect a small gain at 1 to 3 items.
5. **Fake items labelled "not an item"** during SFT. Cheap, but untested for Qwen with LoRA. [Pix2Seq]
6. **Asking for the count separately** as a review flag only. [Count is there]

### Keeping unseen classes
1. Always report novel-class results beside seen-class results, zero-shot included.
2. Try mixing weights: final = (1 - a) * tuned + a * original, with a near 0.25. Costs no training. Shown on a detector only. [Losing the name]
3. Prefer RL over full SFT if unseen classes matter. [DiVE-k, Visual-RFT] Evidence is one split per dataset and no error bars.
4. If LoRA is used, show the seen-class gain. Keeping novel accuracy while learning nothing is not a success. [DiVE-k]

## 8. Claims to avoid
- "VLMs generalise better to unseen classes than detectors." The evidence is mixed and depends on the prompt.
- "Fine-tuned VLMs need less data than detectors." DetPO points the other way. Beyond CNNs does not test detection.
- "We discovered that SFT improves boxes and harms counts." VLM-R1 and Falcon-HD reported close versions.
- Comparing our AP with published AP when our confidences are constant.

## 9. Not read, or not read in full
- **2609.36426 supplement** (69 pages, separate arXiv file): not read. Main paper read in full.
- **2412.15979 MR-GDINO supplement**: not read.
- **2511.21631 Qwen3-VL**: full HTML read, but its large benchmark tables are missing from the HTML.
- Plots in all HTML papers were read through captions and text only.
- Found but **not read** (reading limit); nothing above relies on them: RF-DETR 2511.09554; 2601.16895; Florence-2 tuning 2503.04918; CoT4Det 2512.06663; WinARDet 2610.19419; ChatRex 2411.18363; Foundational few-shot detection 2312.14494; CrowdVLM-R1 2504.03724; GroundCount 2603.10978; DitHub 2503.09271; 2604.10039; 2511.17722; 2605.03642.
- The original GDINO, OWLv2 and YOLO-World papers were not read. Their numbers come from the benchmark papers above. I have no YOLO-World evidence to report.
