# food: tray billing, food datasets, checkout, and what is left for us

Fifteen papers read. Plain text = what a paper shows. **[I]** = my inference for TahamajaNet. Notes are in this folder, one per key.

## 1. Short answers
**Has someone done our exact task?** In about 20 web searches we found no paper that combines (a) photos of Saudi or Arab cafeteria trays, (b) labels made by a vision-language model, (c) a public release, (d) exact-list scoring with counts, and (e) a study of training on those labels. Write "we found none", not "the first": one Saudi food preprint and several systems could not be opened (section 9).

**What is already done, so we cannot claim it:**

| Idea | Earlier work |
|---|---|
| Billing a food tray from one photo | 1711.05128; bento2021; 1912.05007 (till counting) |
| Box + deep feature + nearest neighbour, with a menu that changes | 1903.00858 |
| Score = whole list exactly right (our "Dish-Correct" / exact tray score) | cAcc in 1901.07249 |
| Model drafts labels, person corrects, data released | 2106.14977; 2508.09966 |
| SAM-helped masks on canteen trays | flic2026 |
| Choosing machine labels by agreement of two predictions | 1904.04978 |
| Food detection on unseen dishes with a Base / Novel split | ovfood2026 |
| A Middle Eastern food dataset | mefood2023 |

**Closest system:** 1903.00858. It leaves open: counts and bills, whole-tray accuracy, measured label quality, public data, and seen against unseen dishes.

## 2. Where the papers agree
1. **More items, worse results.** RPC exact lists: 73.2 / 54.7 / 42.5% from easy to hard (1901.07249). Vision-language models lose 12-19 points with several products (2504.06925, four models). Tray accuracy falls to .478 at six items (1711.05128).
2. **Box scores hide bill errors.** 96.57 mAP50 goes with 56.68% exact lists (1901.07249, Table 3). In 1904.04978 one score fell while the other rose.
3. **Wrong name is a larger problem than wrong place, for unseen-dish detectors.** Wrong dish causes 92.0% of false boxes on ZSFooD, background 1.1% (ovfood2026, Table 11). Look-alikes are also the stated problem in 1711.05128, bento2021 and mefood2023.
4. **New sessions are harder.** .98 to .93 on later days (1912.05007); 99.1 to 87.7 for the best validation model (bento2021). Other things changed too, so the size is only a hint.
5. **Checking is under-reported.** We saw no chance-corrected agreement figure (such as kappa) in any of these papers, and no food paper gives a measured error rate for its model-made labels. The one figure is from retail: 90.7% of the photos kept by count agreement were right (1904.04978).

## 3. Where they conflict, and why
| Question | One side | Other side | Likely reason |
|---|---|---|---|
| Do machine labels help? | +7 points when two heads must agree (70.80 to 77.91, 1904.04978); about +3% when people checked them (1912.05007) | No gain unchecked (1912.05007); slightly worse when chosen by confidence alone (70.80 to 69.03, 1904.04978) | Filtering or checking matters more than adding. 1904.04978 also tuned on its test photos |
| Is zero-shot good enough? | Food vs not-food on tidy trays: 91.98, near trained models (flic2026) | Messy trays: 31.77 (flic2026). Naming unseen dishes: AP50 15.1 vs 90.0 for seen (ovfood2026) | Finding food is easier than naming it |
| Does a new dish need a trained model? | No: 1-3 template photos (1903.00858) | Name-only open-vocabulary detector (ovfood2026) | Different inputs: photos vs a name. Nobody here compares them |
| Is "tray accuracy" comparable? | TA ignores extra items (1711.05128) | cAcc needs the exact list (1901.07249) | Definitions differ. Never put them in one column |
| Which split? | Random (2105.05409) | By plate (2103.03375), by day (1912.05007) | Random is easier when photos repeat |

## 4. Comparison of the closest work
| Paper | Scene | Photos / classes | Items per photo | Method | Main result | Whole list exact? | New dishes tested? |
|---|---|---|---|---|---|---|---|
| 1903.00858 | buffet tray, Japan | 195 test trays / about 50 per meal | 11.0 | SSD + ResNet50 + nearest neighbour | F .787 | no | handled, not measured apart |
| 1711.05128 | canteen tray, Italy | 1,010 / 65 | 1-9 | YOLOv2 + food mask | F2 .905, TA .764 | no (extras ignored) | no |
| bento2021 | bento plate, Taiwan | 2,025 crops / 22 | 4 parts | fixed mask + CNN + depth | 96.3% of crops | no | no |
| 1912.05007 | beer-tent till | 1,110 / 15 | 2.43 | detectors | area .98, later days .93 | no | no |
| flic2026 | canteen tray, Italy | 802 / 36 | 2.9 (full trays) | segmentation + menu | IoU 93.6 full, 77.2 leftovers | no | no |
| 1901.07249 | shop products, staged | 30,000 / 200 | 12.26 | FPN on pasted scenes | cAcc 56.68% | **yes** | no |
| 1904.04978 | same as RPC | same | 12.26 | + agreement-chosen labels | cAcc 80.51% | **yes** | no |
| ovfood2026 | trays and meals | 228 and 256 classes | - | CLIP-text detector | unseen AP50 15.1 | no | **yes** |
| **Ours now** | Saudi cafeteria tray | 3,702 / 32 | 1.33 | Qwen 7B + SAM 3 + DINOv2 | draft: 92.9 / 61.8 / 28.6% for 1 / 2 / 3+ items (no logs; machine labels) | yes | no |

Our trays hold far fewer items than every other set in this table that reports a figure: 2,625 of 3,702 photos have one. A reviewer may call this near single-dish recognition. Some of the gap may be items our labels miss **[I]**.

## 5. How food and checkout datasets were made
"-" = not stated in the paper.

| Dataset | Collected | Labelled by | Model in labelling? | Checking | Agreement or error figure | Consent / privacy | Licence / release | Split | Unseen dishes |
|---|---|---|---|---|---|---|---|---|---|
| JISS-22 (1903.00858) | real restaurant, 22 meals | - | no mention | - | - | - | not released in paper | by meal templates | handled, no score |
| RPC (1901.07249) | staged | -; list, points, boxes | no mention | - | - | no people in scene | public; licence - | single vs pile | no |
| Oktoberfest (1912.05007) | till video, 11 days | by hand, boxes; who is not stated | tracker for 6,800 extra frames | people reviewed tracks | - | -; waiters visible | photos, video and models public; licence - | small test + last two days | no |
| Nutrition5k (2103.03375) | company cafeteria | scale + recipe | no | measured | +-1 g scale; people guessing portions err 41-53% on 10 photos | - | public | by plate, 90/10 | no |
| FoodSeg103 (2105.05409) | recipe web photos | company, masks | no | authors refined, about a year in all | - | Asian part held back as confidential | main part public | random 70/30 | 112-class transfer only |
| MyFoodRepo-273 (2106.14977) | app users | trained annotators | **yes, drafts masks and names** | one person per photo, can ask the user | - ("time saved: data not shown") | opt-in, anonymised | CC-BY | hidden tests, same process | no |
| MEFood (mefood2023) | web search | - | similarity tool for repeats | manual look | - | - | no link seen | 46,908 / 5,176; best epoch picked on test | no |
| FoodNExTDB (2504.06925) | 100 trial participants | seven experts, at least three per photo | no | overlap of experts | weights in the score, no kappa | trial participants | public on GitHub; data licence not seen in paper | test only | models untrained |
| JFB (2508.09966) | app users | **GPT-4o**, then users | **yes** | one person checked all | - | informed consent; faces and camera data removed | CC-BY | test only | models untrained |
| MM-Food-100K (2508.10429) | 87,000+ paid uploaders | people + AI mixed | **yes** | two AI review stages | - | wallet identity | CC BY-SA 4.0 on arXiv page; 10% public | 80/10/10, hash for repeats | no |
| FLIC (flic2026) | canteen, 22 days | people click, SAM outlines, menu gives name | **yes, masks** | manual fix | +-1 g scale; none for names | no identity; ethics approval said not needed | Drive link; no data licence | two-fold, day not mentioned | no |
| External set in ovfood2026 | recipe sites | two people in turn | no | second saw the first's boxes | 32 of 530 boxes (6.0%) had been missed | - | labels promised | test only | yes |
| **Ours now** | cafeteria camera | Qwen 72B + SAM 3 + clusters | **yes, all** | people named clusters only | **none** | to settle | to settle | repeats across splits possible | no |

## 6. What a reviewer would expect from us [I]
Must have:
1. **A human test set made without seeing machine output**, two or three people on at least part of it, agreement printed. Precedent: at least three experts in 2504.06925. Trap to avoid: 2508.09966. Size and split plan: `../data_eval/SYNTHESIS.md`, sections 4-5 (about 400 trays).
2. **A label error table**: missed, extra, wrong dish, wrong count; overall, per class, and for 1 / 2 / 3+ items. No food paper here gives this for model-made labels, so it would be a real contribution.
3. **Split by visit and day**, repeats removed, reference photos only from training visits (2103.03375, 1912.05007).
4. **Exact-list accuracy credited to RPC as cAcc**, with ACD, errors per wrong tray, intervals, and results by item count.
5. **Permission, people and licence settled**: site permission, faces and card details removed, data licence, lasting host with a DOI. 2105.05409 could not release part of its data.
6. **Simple rivals**: closed-set detector; 1903.00858-style nearest neighbour; untrained VLM; SAM 3 with names.
7. **Counts per class and a merge/drop log.** Six classes under 10 items cannot carry a claim.

Will be asked:
- How much human time did the pipeline save? Log minutes per tray (2106.14977 did not show its data).
- Why trust a Qwen teacher, a Qwen student and Qwen-made test labels together?
- Does it work at a second site or month?
- Why a VLM, if 1-3 photos per new dish are enough?

## 7. The open gap
**Stated narrowly:** among the papers read here, none measures how wrong model-made food labels are, then trains on them and scores the result on independent human labels by exact tray list. The data_eval theme asked whether food work had already done this; we did not find it.

Second gap: none compares, on trays, naming an unseen dish by text (VLM) with naming it by a few photos (nearest neighbour), nor measures unseen dishes before and after fine-tuning. ovfood2026 has the right split but reports no score before Base training.

**The VLM reason is not supported yet.** The evidence here is mixed: untrained VLMs reach 70-75% on subcategories for the best three (2504.06925), while a region-text detector finds unseen dishes at 15.1 AP50 (ovfood2026). Neither is our model or our food. It must be tested.

## 8. Ranked recommendations [I]
1. **Make the blind human test set and the label error table first** (2504.06925, 2508.09966, 2106.14977). Every other claim rests on it.
2. **Ask the cafeteria for till receipts and daily menus.** Receipts are list labels that no vision model touched (1901.07249 Sec. 3.2.1; 2103.03375 for truth at capture). Menus narrow the names (flic2026, 1903.00858). Receipts can be wrong or not match a photo, so check a sample.
3. **Run the unseen-dish test**: hold out whole dishes, with name-leak checks (ovfood2026); compare the VLM before LoRA, after LoRA, and nearest neighbour with 1-3 photos (1903.00858). Score finding and naming apart.
4. **Change the pipeline to agree-or-ask**: keep a tray when two unlike models give the same list, send the rest to a person (1904.04978, 2106.14977). Also check a random share of agreed trays, since both can be wrong together.
5. **Compare raw, agreement-filtered and human-fixed labels** for training, on the same photos, with several seeds. This settles the conflict in section 3.
6. **Collect more trays with 3+ items** before claiming "tray" difficulty; we have 141.
7. **Reword claims**: drop "new metric", "first food billing" and "first Middle Eastern food set". Safe wording: "a Saudi cafeteria tray dataset with measured label error, and a study of training on its labels".

## 9. Not read
**Could bear on what we claim as new; read before submission**
- UNIMIB2016 original, Ciocca et al., https://doi.org/10.1109/JBHI.2016.2636441: no open copy found. Known only through 1711.05128 and flic2026.
- Saudi traditional food preprint, preprints.org 202610.2117: site blocked automated access. A search snippet says 13 dishes and about 3,000 images. **Most important one to open by hand.**
- Patents US 12608962, 12394205, 10061490 (tray checkout), and the vendor system "Seefood": seen in search results only.
- Smart canteen comparison https://arxiv.org/abs/2001.00367; canteen-to-daily transfer https://arxiv.org/abs/2403.07403; "Automatic cashier" plate detection (Atlantis 2017); SmartNets 2025 paper: downloads were slow or failed.
- A Roboflow Saudi food set (12 classes, about 1,900 images by snippet): no paper.

**Less central**
- FoodSAM https://arxiv.org/abs/2308.05938, FoodInsSeg, UECFoodPix Complete, Food2K https://arxiv.org/abs/2103.16107, DiningBench, SalientFusion https://arxiv.org/abs/2509.03873: not read for time.
- ZeSF, the source of ZSFooD: behind a paywall.
- Later RPC methods (prototype checkout, ECCV 2022; E2MF2Net, PMC12565501): not read; any newer "best cAcc" must be checked there.

**Read with gaps:** web copies of several papers lack figures, and ovfood2026 lacks equation symbols and its supplementary files. 2106.14977 was read in the journal version.
