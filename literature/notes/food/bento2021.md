# A Framework of Visual Checkout System Using Convolutional Neural Networks for Bento Buffet
Mei-Yi Wu, Jia-Hong Lee, Chuan-Ying Hsueh. Sensors 21(8):2627, 2021. https://doi.org/10.3390/s21082627
**Grade: C+.** Read in full. Must be cited as an earlier billing system. Evidence is weak: crop-level only, tuned on test.

## Problem and method
Price a bento plate from a colour + depth camera (Kinect) under fixed lights.
1. Find the round plate with a Hough transform; cut it with a fixed four-part mask.
2. Classify each part with a CNN.
3. Estimate volume from depth; above a set volume, charge double.
4. Second stage: if more than alpha = 1 test crops of class I go to class J, treat I and J as look-alikes and train a small classifier for them.

## Data and protocol
22 dishes, 2,025 crops (1,613 train, 412 validation), and 220 test crops (10 per dish) from a separate session.

| Accuracy on crops | five-fold validation | separate test |
|---|---|---|
| Inception-v4 | 99.11 | 87.7 |
| ResNet50 | 90.67 | 98.6 |
| AlexNet | 86.51 | 94.5 |
| two-stage (theirs) | - | 96.3 |

Dataset practice: not released; no agreement, consent or unseen-dish test.

## What it shows, and overclaims
- The best validation model was the worst of those listed on the new session: validation crops did not predict later use.
- Look-alike groups were chosen from the TEST confusion matrix, so 96.3 is optimistic. Plain ResNet50 is higher anyway.
- No share of correct plates or correct bills is given.

## Limitations
- My inference: needs one plate shape and fixed compartments.

## Quotes
> Sum up the price for each food on the food plate and display it on the screen
(Sec. 3.1)
> the confusion matrix of the first stage result on the test dataset is shown in Figure 14
(Sec. 4.3)
> The execution time overhead of the proposed method is very light
(Sec. 4.3, last third)

## For TahamajaNet (inference)
- CITE as earlier food billing; AVOID saying nobody has priced Asian or multi-dish plates.
- REPORT a separate-session test and never choose class groups on it.
