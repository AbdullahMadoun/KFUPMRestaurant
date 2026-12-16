# MEFood: A Large-Scale Representative Benchmark of Quotidian Foods for the Middle East
Mohammed Yusuf Ansari, Marwa Qaraqe. IEEE Access 11:4589-4601, 2023. https://doi.org/10.1109/ACCESS.2023.3234519
**Grade: B-.** Read in full. Main Middle Eastern food set we could read. One dish per photo, web images, model chosen on the test set.

## Problem and method
Name the single dish in a photo. Four ImageNet networks are tuned (Adam, batch 32, 50 epochs) and then combined.

**Label process:** residents of Qatar suggested the dish list; photos came from Google, Bing and Instagram by English and Arabic search; people inspected, cropped and removed repeats, helped by a similarity tool.

## Data and protocol
52,084 photos, 70 classes; 46,908 train and 5,176 test.

| Table 1 | top-1 | top-5 |
|---|---|---|
| ResNet-50 | 94.93 | 99.34 |
| ConvNeXt-tiny | 94.66 | 99.01 |
| EfficientNet-V2 | 94.53 | 99.03 |
| MobileNet-V3 | 94.22 | 98.95 |

The combined model reaches 96.17 top-1.

Dataset practice: no annotator count, agreement, consent, image rights or download link seen in the paper.

## What it shows, and overclaims
- The four networks are within 0.7 points. Weights were kept at the best TEST epoch, so all values are optimistic.
- "Representative" rests on interviews in one country.

## Limitations
- Stated: many dishes look alike (kofta and falafel, hummus and mutabbal; mandi-type rice dishes).
- My inference: no trays, counts or unseen dishes; web photos may repeat across splits despite cleaning.

## Quotes
> some Arabic dishes (e.g., Balaleet) did
(Sec. II.B; the sentence goes on to say too few images came from English searches)
> weights at the end of epochs that resulted in maximal test set classification accuracy
(Sec. IV)
> Middle Eastern food is especially challenging to classify because most dishes have a similar base (e.g., Arabic bread or rice)
(Sec. V.C, last third)

## For TahamajaNet (inference)
- AVOID "first Middle Eastern / Arab food dataset". "Saudi cafeteria trays with several dishes" is narrower; we found no other in our searches.
- TEST Arabic and English dish names in prompts.
- REPORT errors among rice dishes separately; rice is 1,521 of our 4,938 items.
