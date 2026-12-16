# Main contribution: brainstorm (16 December 2026, nothing decided)
Evidence and links: `literature/notes/recent_2025_2026/SYNTHESIS.md`.

## What changed after reading the recent papers
1. **Candidate A cannot be the headline as it was written.** It said filtering drops dishes mostly on full plates, and this makes
   a good model look like it over-counts. Three problems:
   - The general idea is published (B-FOR; Incomplete benchmarks; REVEAL).
   - In v3 the loss per dish is nearly the same at every fullness (41%, 47%, 51%, 45%).
   - The draft compares epoch 2 with epoch 6 (over-count 11.4% to 46.5%). If both used the same test labels, missing labels
     are equal in both rows and cannot explain the rise alone. The later model must list more. Why is unknown.
2. **The opposite explanation got stronger.** VLMs also list too many items on weighed, human-labelled canteen plates.
   Falcon-HD showed that ordinary fine-tuning can increase duplicates.
3. **Both new-dish routes exist already** in general form: photos (No time to train, SearchDet), both (RAR). Only the test is ours.
4. **The dataset is small** next to DishSeg24k. Size cannot be the selling point.

## What is still open (not found in the searches so far)
- A cafeteria dataset with Saudi dishes, boxes, masks and billable names.
- How much each step of a VLM labelling pipeline (find, mask, cluster, human review of groups) loses, measured on full lists.
- The same model errors sorted into duplicate, split dish, real unlabelled dish, not food, and traced to the labels.
- New dishes scored as a complete bill, not one crop at a time.

## Proposed main contribution
**An audited Saudi cafeteria dataset, showing what automatic labelling with human review of groups misses, and how those misses
change the conclusions about models.** New dishes without retraining is the application.

| Part | Claim to test | Dies or shrinks if |
|---|---|---|
| Dataset | Labels with a measured error rate, released with the dropped items marked | No one checks whole test photos |
| Audit | Reviewing groups of crops cannot reveal dishes that were dropped before grouping | Reviewers did look at whole photos, or v3.2 recovered the items |
| Effect on models | Part of the over-count is missing labels, part is duplicates or splits; report the shares | Nearly all extras have one cause (still a result, but a smaller one) |
| New dishes | Photos, menu, or both, scored on the whole bill | One restaurant: say "new dishes", never "new restaurants" |

## Design changes
1. Never delete an uncertain item. Keep it, mark it "unsure", and do not count it as background in training.
2. Give each photo a missing-dish score. Review high scores first. Do not throw those photos away.
3. Sort extra predictions into the four causes before adding any count loss.
4. New-dish test: 5 different random sets of example photos, report the spread. Add a 5-example setting where the data allows.
5. Add "No time to train" as a baseline and credit RAR for the "both" route.
6. Test name + photo together for dishes with 1-3 photos, Arabic names and aliases, and negative examples.
7. Keep Qwen2.5-VL-7B for now. A newer model is not clearly better at listing food.
