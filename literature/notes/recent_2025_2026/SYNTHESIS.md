# Recent papers (2024-2026) that can change the contribution or the design
Written 16 December 2026. "Ours" marks inference about TahamajaNet. Full texts are kept locally, not in the repository.

## What each paper did

| Paper | Read | Main facts | Effect on us |
|---|---|---|---|
| [Canteen VLM benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC13764829) (Nutrients, Oct 2026) | main text; not appendices | 200 photos, 870 weighed items, 26 open configurations. Qwen2.5-VL-7B best open model, F1 0.68 [0.66, 0.71]; Qwen3.5-9B 0.65. With an LLM judge the order flips (0.61 vs 0.65). GPT-5.5 lists 5.4 items per photo against 4.35 labelled; GPT-4o 4.5. Precision 0.77 to 0.60, recall 0.72-0.78. Asking for short names did not fix it. | Extra items also appear when people labelled and weighed the plate. So extras can be real model errors. The authors did not sort the extras by cause. |
| [B-FOR](https://arxiv.org/abs/2608.29232) (2026) | main text except the end of the method; supplement | On 100 COCO photos checked by hand, 48% of top detections were real but unlabelled objects (VOC-trained), 42% (COCO-trained). | "A false positive is often a real unlabelled object" is already shown. |
| [Incomplete benchmarks](https://arxiv.org/abs/2609.21822) (2026) | full; own note in `data_eval/` | Missing objects are the main label error in four datasets. On KITTI, corrected labels flip tuned and zero-shot models. | "Missing labels mislead evaluation" is already shown. |
| [REVEAL](https://arxiv.org/abs/2505.16149) (2025) | full | Several VLMs vote to find missing labels in six image-classification test sets. Image level, no boxes or counts. VLMs rarely answer "none". | "VLMs can find missing labels" is already shown. Do not trust one VLM to say nothing is missing. |
| [Building blocks for semi-supervised detection](https://arxiv.org/abs/2503.18903) (2025) | main text | Random removal of 20% / 50% of KITTI boxes: mAP 47.16 to 41.91 / 29.43. Scores each photo for missed detections. Dropping every photo with a miss lowered mAP (48.45 to 47.47). | Keep incomplete photos, but mark them. Score each photo for missing dishes. |
| [RemoteDPL](https://doi.org/10.1109/TGRS.2025.3581206) (TGRS 2025) | full | Recovers low-confidence labels in dense regions of aerial images. The recovery step adds 0.10 mAP (82.95 to 83.05). | "Filters lose labels in dense scenes" is already argued, though shown only by example there. |
| [Per-object co-teaching](https://arxiv.org/abs/2511.09955) (2025) | full | VLM-made labels on KITTI: 31.12 to 46.61 mAP50 by ignoring suspicious boxes rather than photos; 57.97 with 10% human labels; 90.3 with all human labels. | Filtering bad labels does not replace human labels. A small human part is worth a lot. |
| [Spacecraft pseudo-labels](https://arxiv.org/abs/2602.04699) (2026) | to the zero-shot results | VLM labels, several views of each photo merged, confidence cut, small student. One object per photo. | Merging several views is a cheap way to label. Says nothing about full plates. |
| [No time to train](https://arxiv.org/abs/2507.02798) (2025) | full | SAM 2 regions + DINOv2 example memory, no training. 36.8 nAP on COCO 30-shot. Unstable with 1-3 examples, steadier from 5. | This is our "photos" route. Use it as a baseline, not as our idea. |
| [SearchDet](https://arxiv.org/abs/2409.18733) (2024) | full | SAM + DINOv2 with web photos as examples. Removing negative examples: 59.34 to 45.80 mAP. | Same family. Worth testing negative examples (empty plate, tray, tissue). |
| [RAR](https://arxiv.org/abs/2403.13805) (2024) | full | Examples shortlist k names, a VLM picks one. With Qwen2.5-VL-7B on EVA-CLIP, 4 examples: average 70.8 to 78.1; Food101 78.1 to 85.9; Flowers fell 97.6 to 92.3. The VLM was tuned to rank. | This is our "both" route. Credit it. It can also make naming worse. |
| [Retrieve and Segment](https://arxiv.org/abs/2602.23339) (2026) | main text | Joins class names and example photos. The name adds 7.48 mIoU with 1 example, 1.02 with 10. FoodSeg103: 27.2 zero-shot, 42.8 with 1 example, 52.2 with 20; best fully supervised listed 45.1. | Use name and photo together when a dish has 1-3 photos. |
| [MetaFood prompts](https://openaccess.thecvf.com/CVPR2026_workshops/MTF) (Horvath, CVPR workshop 2026) | main text | Names only, frozen CLIP. Turkish dishes 41.5% to 44.6% with aliases (intervals overlap); Central Asian about 13%. | Menu names alone may be weak for local dishes. Add Arabic names and aliases. |
| [DishSeg24k](https://arxiv.org/abs/2607.23070) (2026) | full | 24,096 photos, 112,281 dishes, 278 classes, 4.66 dishes per photo, human-corrected masks. | Our 3,702 photos with about 1.3 items cannot compete on size or fullness. |
| [YOLO-MCD](https://doi.org/10.1111/1750-3841.71484) (2026) | to the ablations | 2,666 photos, 88 classes, 1-6 dishes. Rice over 7,000 items. Trained detector 91.2 mAP50 on its own canteens. No new-dish test. | Trained detectors do well on known dishes. That does not contradict our finding about new ones. |
| [AraCuisine](https://arxiv.org/abs/2612.07244) (2026) | to the error analysis | 65,000 Arabic recipes, text only. | Source of Arabic dish names and spelling variants. Its tables list no Arabic tray dataset with boxes. |

## Our own check on v3 (16 December 2026)
Items listed before the last kept item, by how many items the AI listed:

| AI listed at least | Earlier items | Lost | Rate |
|---|---|---|---|
| 2 | 1,313 | 537 | 41% |
| 3 | 608 | 287 | 47% |
| 4 | 186 | 95 | 51% |
| 5+ | 87 | 39 | 45% |

The chance of losing a dish hardly depends on how full the plate is. Full plates are incomplete more often mainly because they
have more dishes to lose. Limits: the last listed item is not seen when it is lost, and some lost items may not be food.

## Not read
- MMM 2026, [Food recognition with VLMs: search re-ranking or RAG?](https://ink.library.smu.edu.sg/sis_research/11036): page could not be downloaded. Closest food paper to the "both" route; must be read.
- [Survey of annotation errors](https://doi.org/10.1007/s10462-026-11502-z): no full text.
- [Canteen waste with VLMs](https://doi.org/10.1007/978-3-032-05179-0_3): not attempted yet.
