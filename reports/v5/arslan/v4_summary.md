# Pan-cancer phenotype ceiling v4

Circular pairs removed: 10 (list: `v4_circular_pairs.csv`). Flagged hypermutation-associated pairs (>50% of mutants MSI-H/POLE, not removed): 410.

"Did not pass" = image AUC <= ceiling + 0.02. Ceiling folds: random = StratifiedKFold(3)x5 (as v3); site = hospital-grouped StratifiedGroupKFold(3)x5.

## all pairs (circular removed)

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 739 | 0.629 | 0.558 | 36% | 46% (139) |
| H&E morphology only | site | 739 | 0.629 | 0.553 | 31% | 41% (139) |
| + molecular subtype, MSI | random | 795 | 0.624 | 0.735 | 70% | 76% (148) |
| + molecular subtype, MSI | site | 795 | 0.624 | 0.736 | 68% | 71% (148) |
| + hypoxia, aneuploidy (no TMB) | random | 795 | 0.624 | 0.742 | 73% | 79% (148) |
| + hypoxia, aneuploidy (no TMB) | site | 795 | 0.624 | 0.742 | 72% | 79% (148) |
| + TMB | random | 795 | 0.624 | 0.766 | 87% | 90% (148) |
| + TMB | site | 795 | 0.624 | 0.769 | 87% | 89% (148) |

## all pairs (circular removed) — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 336 | 0.610 | 0.506 | 20% | 28% (85) |
| H&E morphology only | site | 336 | 0.610 | 0.501 | 17% | 22% (85) |
| + molecular subtype, MSI | random | 392 | 0.603 | 0.546 | 41% | 63% (94) |
| + molecular subtype, MSI | site | 392 | 0.603 | 0.539 | 36% | 55% (94) |
| + hypoxia, aneuploidy (no TMB) | random | 392 | 0.603 | 0.558 | 46% | 68% (94) |
| + hypoxia, aneuploidy (no TMB) | site | 392 | 0.603 | 0.556 | 45% | 68% (94) |
| + TMB | random | 392 | 0.603 | 0.654 | 73% | 85% (94) |
| + TMB | site | 392 | 0.603 | 0.646 | 73% | 84% (94) |

## image significant (p_adj<0.05)

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 246 | 0.686 | 0.578 | 21% | 36% (73) |
| H&E morphology only | site | 246 | 0.686 | 0.569 | 18% | 32% (73) |
| + molecular subtype, MSI | random | 251 | 0.686 | 0.799 | 75% | 78% (73) |
| + molecular subtype, MSI | site | 251 | 0.686 | 0.800 | 73% | 71% (73) |
| + hypoxia, aneuploidy (no TMB) | random | 251 | 0.686 | 0.813 | 77% | 84% (73) |
| + hypoxia, aneuploidy (no TMB) | site | 251 | 0.686 | 0.816 | 77% | 82% (73) |
| + TMB | random | 251 | 0.686 | 0.826 | 84% | 88% (73) |
| + TMB | site | 251 | 0.686 | 0.826 | 84% | 88% (73) |

## image significant (p_adj<0.05) — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 95 | 0.680 | 0.536 | 14% | 20% (44) |
| H&E morphology only | site | 95 | 0.680 | 0.522 | 13% | 18% (44) |
| + molecular subtype, MSI | random | 100 | 0.684 | 0.618 | 41% | 66% (44) |
| + molecular subtype, MSI | site | 100 | 0.684 | 0.611 | 36% | 55% (44) |
| + hypoxia, aneuploidy (no TMB) | random | 100 | 0.684 | 0.649 | 47% | 75% (44) |
| + hypoxia, aneuploidy (no TMB) | site | 100 | 0.684 | 0.643 | 45% | 73% (44) |
| + TMB | random | 100 | 0.684 | 0.702 | 61% | 82% (44) |
| + TMB | site | 100 | 0.684 | 0.702 | 61% | 82% (44) |

## image significant, non-hypermutator cancers

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 76 | 0.687 | 0.540 | 12% | 18% (34) |
| H&E morphology only | site | 76 | 0.687 | 0.528 | 11% | 15% (34) |
| + molecular subtype, MSI | random | 81 | 0.688 | 0.583 | 33% | 62% (34) |
| + molecular subtype, MSI | site | 81 | 0.688 | 0.584 | 30% | 50% (34) |
| + hypoxia, aneuploidy (no TMB) | random | 81 | 0.688 | 0.605 | 41% | 71% (34) |
| + hypoxia, aneuploidy (no TMB) | site | 81 | 0.688 | 0.586 | 38% | 68% (34) |
| + TMB | random | 81 | 0.688 | 0.695 | 57% | 79% (34) |
| + TMB | site | 81 | 0.688 | 0.691 | 58% | 79% (34) |

## image significant, non-hypermutator cancers — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 76 | 0.687 | 0.540 | 12% | 18% (34) |
| H&E morphology only | site | 76 | 0.687 | 0.528 | 11% | 15% (34) |
| + molecular subtype, MSI | random | 81 | 0.688 | 0.583 | 33% | 62% (34) |
| + molecular subtype, MSI | site | 81 | 0.688 | 0.584 | 30% | 50% (34) |
| + hypoxia, aneuploidy (no TMB) | random | 81 | 0.688 | 0.605 | 41% | 71% (34) |
| + hypoxia, aneuploidy (no TMB) | site | 81 | 0.688 | 0.586 | 38% | 68% (34) |
| + TMB | random | 81 | 0.688 | 0.695 | 57% | 79% (34) |
| + TMB | site | 81 | 0.688 | 0.691 | 58% | 79% (34) |
