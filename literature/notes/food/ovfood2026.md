# Visual Food Object Detection via Open-Vocabulary Learning
Shoulong Liu, Guorui Sheng, Shaojie Zhou, Bolin Yang, Weiqing Min, Shuqiang Jiang. Journal of Food Science 91(9):e71414, 2026. https://doi.org/10.1111/1750-3841.71414 (read at PMC13544593)
**Grade: B+.** Read in full except supplementary files; the web copy drops equation symbols. The one paper here with a proper unseen-dish detection test: three seeds, leak check, error analysis. No VLM of our type is compared.

## Problem and method
Train boxes on seen ("Base") dishes, then find unseen ("Novel") dishes by name.
- Faster R-CNN, ResNet-50, region features matched to CLIP text.
- **DPDN:** a small network predicts a Gaussian from each region feature, samples from it, and uses the sample to weight 3-8 of 10 fixed prompt sentences. A KL term keeps the Gaussian near standard.
- **DA-MIL:** Food2K photos have a dish name but no box. The top 5 regions for that name share the loss, weighted by how object-like each is (temperature 1.0).
- SGD, rate 0.02, 180,000 iterations, 4 boxed + 16 named images per batch.

**Leak check:** any Food2K class that matches a Base or Novel name is removed (exact match after clean-up, keyword inclusion, word overlap >= 0.60, string similarity >= 0.86, synonym list). 249 classes removed for ZSFooD.

## Data and protocol
ZSFooD 184 Base / 44 Novel dishes; UEC-Food256 205 / 51.

| AP50 | Novel | Base |
|---|---|---|
| ZSFooD: Detic | 5.4 | 90.6 |
| ZSFooD: CLIFF | 10.4 | 89.7 |
| ZSFooD: theirs | 15.1 | 90.0 |
| UEC-Food256: CLIFF | 15.2 | 22.5 |
| UEC-Food256: theirs | 16.5 | 22.6 |

Three seeds on ZSFooD (Table 10), Novel: baseline 10.81 +- 0.26, full 14.89 +- 0.50.
External set: 195 web photos, 530 boxes, AP50 40.7. One person drew boxes; a second confirmed 498 and added 32 missed ones (6.0%).

## What the ablations show, and overclaims
- Gains on unseen dishes are steady but small. Seen 90.0 against unseen 15.1 is the main fact.
- Named photos with the simple "best region" rule cut Base from 89.92 to 70.21 (Table 3).
- Wrong dish name causes 92.0% of false boxes and background only 1.1% (Table 11, score cut 0.30).
- Their baseline (10.7) already matches the best rival (10.4), so part of the lead is the starting setup.

## Limitations
- Stated: look-alike dishes, occlusion, no real production test.
- My inference: the second annotator saw the first one's boxes, so 94% is not independent agreement. The paper does not test the detector BEFORE Base training, so it cannot say what fine-tuning cost.

## Quotes
> The detector was trained with box annotations for Base categories and evaluated on disjoint Novel categories not observed during training
(Sec. 2.1)
> the model more often predicts the wrong food class than a non‐food region
(Table 11)
> The limited external evaluation supports practical plausibility, but human verification remains necessary
(Sec. 4, last third)

## For TahamajaNet (inference)
- ADOPT the Base / Novel split and the name-leak check, including merged and renamed classes.
- ADD what is missing: score unseen dishes before and after LoRA, with 1-3-photo nearest neighbour as baseline.
- SPLIT errors into found-but-misnamed and missed. For unseen dishes, naming may be the weak step.
