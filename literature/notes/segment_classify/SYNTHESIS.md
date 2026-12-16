# From a food region to a dish name: synthesis
Eleven papers read in full (one in two versions); reference lists and figure images were not read. Notes are next to this file. Only SAM 3 tests real meal photos, and DINOv2/v3 report Food-101. Everything else is transfer from birds, fungi, aircraft and everyday objects, so each recommendation is a hypothesis to test on our trays. "Inference" marks my own step.

## Short answers
1. **Does the mask help classification?** No paper read shows that it does for photos like ours. Cropping to the box helps or is neutral. Erasing the background is worse than cropping on 4 of 6 test sets and worse than the full photo on 3 of 6 (2411.15933 v2). It wins where backgrounds are swapped or constant. Two gaps: nobody tested trays where a box contains a neighbour's food, and the crop/erase comparison used fine-tuned networks, not frozen DINO features. Masks remain useful as annotation and for removing duplicates.
2. **Which classifier for 3-20 examples next to 1,500?** On frozen features: a cosine layer started from class means and trained with the logit-adjusted loss (2309.10019, 2007.07314). Class means alone match trained heads on classes with under 20 images but lose on frequent ones (1910.09217). Plain cross-entropy is the setting to avoid: 82.6% head, 13.8% tail. The exact combination (frozen features + class-mean start) was not tested: LIFT tested class means together with a small adapter (tail 69.4 vs 63.2 from a random start), and its frozen-encoder row started from text names. None of these papers compares this head with nearest-single-item lookup, which is what we run now.
3. **Can SAM 3 replace the 72B boxes?** Not shown. On food it reaches cgF1 53.4 against 78.3 for a human (2511.16719). It was not compared with Qwen2.5-VL-72B on food boxes. It is well placed as an independent second proposer.
4. **Unseen dishes?** Adding a dish to a class-mean classifier needs only a few photos and no training. Noticing that a dish is new is unsolved for look-alikes, and fully automatic discovery is weak (28-35% on new classes). A person must stay in the loop.

## Comparison table
| Paper | Grade | Question it settles for us | Key number | Main caveat |
|---|---|---|---|---|
| SAM 3, 2511.16719 | A | Can AI check AI labels on food? | Food verifier accuracy: mask check 79.4 (human 76.8); missing-item check 75.1 (human 76.7) | Verifiers were pre-trained on millions of human labels |
| L2R2, 2411.15933 v2 | A | Crop or mask? | Fungi 43.2 full / 43.1 crop / 39.0 erased | Single-object photos |
| LIFT, 2309.10019 | A | Head vs full tuning on a long tail | Tail: CE 13.8, full tuning 53.8, head with LA 68.0, LIFT 73.4 | CLIP, not DINO; no spread |
| Decoupling, 1910.09217 | A | Class means vs trained head | Few-shot 28.1 vs 27.4; many-shot 56.6 vs 61.8 | Old networks |
| Logit adjustment, 2007.07314 | A | Cheapest long-tail fix | ImageNet-LT error 53.1 -> 49.7 with no retraining | Optimises balanced error, not bills |
| Open-set, 2110.06207 | A | Is a special rejection method needed? | Known accuracy vs rejection: correlation 0.95; birds easy/hard 88.3/79.3 AUROC | Balanced classes |
| EGUR-A, 2605.17818 | B | Is confidence a safe alarm on DINOv2? | 44% of confident unknown birds accepted; 87% for aircraft | Rejects 24-70% of known items at its reported points |
| Whitened prototypes, 2605.22492 | B | Free gain for prototypes? | mAcc at k=5: 0.24 -> 0.33; k=20: 0.31 -> 0.51 | No trained-head or k-NN baseline |
| Discovery, long tail, 2506.12515 | B | Can clustering find new dishes? | True 100 classes, 79 estimated; new-class accuracy 28-35% | Settings-sensitive; DINO v1 |
| DINOv2, 2304.07193 | A | Is our encoder adequate? | Food-101 linear, ViT-L: 94.3 | Food-101 steered its training data |
| DINOv3, 2508.10104 | A | Worth swapping? | ViT-L ObjectNet 64.7 -> 74.8; ImageNet-ReaL 89.7 -> 90.2 | Food-101 given only for 7B: 96.9, below SigLIP 2 (97.7) |

## Where they agree
- **Fix the classifier before the features.** Decoupling, LIFT and logit adjustment all get most of the tail gain without touching the encoder.
- **Correct for class frequency once.** In the loss or after training, never both.
- **Find coarsely, name later.** With exact species names SAM 3 returned masks for 6,341 of 9,763 fungi images; with "mushrooms", 9,643. Its own data engine uses the same trick for names it does not know.
- **Look-alikes are the hard case** for rejection, for SAM 3 and for frozen features.

## Where they conflict, and why
- **Frozen or tuned?** LIFT: full tuning costs tail accuracy on ImageNet-LT and Places-LT. But on iNaturalist full tuning (72.7) beats a frozen encoder (57.9) in every group. Those classes are look-alikes that the encoder separates poorly. A small adapter wins in all three. Dishes may fall on either side: measure frozen first, then adapter.
- **Prototypes good or bad?** Good for rare classes, worse for frequent ones, and raw cosine geometry is poor until whitened. Our rice class needs the trained layer; our rare dishes do not.
- **"A good classifier is enough" vs "confidence is unsafe".** Both hold. The first is a ranking over all unknowns; the second looks only at unknowns the model is sure about. A stronger encoder raised known accuracy and confident false acceptance together.
- **Presence token:** improves yes/no presence, lowers counting accuracy (94.0 -> 89.3). Use one setting for finding and another for counting.
- **Balanced accuracy vs bills.** The long-tail papers optimise the mean over classes. A till sees mostly rice. Report both.

## Open gap (what the paper could contribute)
- None of the papers read tests crop vs mask vs mask-pooled features on multi-dish trays, or compares nearest-item, class-mean, whitened and logit-adjusted heads on the same frozen food features.
- None measures unseen-dish rejection with a long-tailed known set at a false-alarm rate a till could accept.
- The claim "the VLM handles unseen dishes better" needs whole dishes held out, with three rivals: zero-shot VLM, coarse SAM 3 + class means from 1/3/5 photos, and an image-text encoder given only the name. These papers neither support nor refute it.

## Recommendations, ranked (inference from the papers named)
1. **Add two checks to the annotation pipeline** (2511.16719): per item "is this box/mask right for this name?", per tray "is any dish missing?". Send failures to a person. Measure the checkers against held-out humans on a few hundred trays first; on food expect roughly 75-80%, not 95%.
2. **Run SAM 3 as a second proposer** with coarse names plus our 32 names. Agreement with the 72B boxes = lower priority; disagreement = human queue. Agreement is not proof, since both can miss the same dish. Merge duplicates at intersection-over-minimum > 0.5. Store names verified absent that a model falsely proposes, and release them.
3. **Classifier bake-off on cached features, no GPU training** (2605.22492, 1910.09217, 2309.10019, 2007.07314): nearest item (now), class mean, whitened class mean, cosine head with logit-adjusted loss. Grouped splits, several seeds, plain and per-class accuracy, groups <10 / 10-99 / 100+. Six classes have fewer than 10 items, so use repeated splits and give intervals.
4. **Input ablation** (2411.15933): crop, crop + erased background, crop with features pooled over the mask; separately for 1, 2 and 3+ items. If masks do not help, drop SAM 3 from inference and save its latency. That latency is not measured here; SAM 3 reports 30 ms per image on an H200.
5. **New-dish alarm** (2110.06207, 2605.17818): raw similarity plus support, contrast, purity and margin from the neighbours we already compute. Hold out whole dishes, easy and look-alike separately. Report false acceptance at 2/5/10% known-item rejection.
6. **Re-cluster with more clusters than expected, then merge by hand** (2506.12515). Automatic class counts ran low in every long-tailed test there, so rare dishes are probably being absorbed.
7. **Encoder swap last:** DINOv3-L and one image-text encoder against DINOv2-L, on the winner of step 3.

Do not fully fine-tune the encoder, use an MLP head, or report a plain cross-entropy linear probe as the linear baseline.

## Not read
- Bianco et al. 2026, "A study on the generalization of DINOv2 features for food recognition tasks" (doi 10.1016/j.iswa.2026.200632): the most relevant missing paper. The repository copy sits behind a bot check, which I did not bypass. Someone with library access should get it.
- MINDI (2612.06304), prototypes with diagonal distances; FungiTastic dataset paper (2408.13632); original Generalized Category Discovery (2201.02609): found, not read, no claims made from them.
- Other search hits not opened: 2308.12127, 2509.15859, 2504.10852, 2401.05352, 2605.15835, 2512.12146, 2605.17630, 2507.02798.
- Parts not read of the papers above: reference lists, and figures (text versions only), so plot-only results are quoted from the authors' words.
