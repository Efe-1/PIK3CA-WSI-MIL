# Pan-cancer phenotype ceiling v4

Circular pairs removed: 10 (list: `v4_circular_pairs.csv`). Flagged hypermutation-associated pairs (>50% of mutants MSI-H/POLE, not removed): 410.

"Did not pass" = image AUC <= ceiling + 0.02. Ceiling folds: random = StratifiedKFold(3)x5 (as v3); site = hospital-grouped StratifiedGroupKFold(3)x5.

## all pairs (circular removed)

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 739 | 0.629 | 0.558 | 36% | 46% (139) |
| H&E morphology only | site | 739 | 0.629 | 0.553 | 31% | 41% (139) |
| + molecular subtype, MSI | random | 795 | 0.624 | 0.733 | 65% | 69% (148) |
| + molecular subtype, MSI | site | 795 | 0.624 | 0.735 | 65% | 66% (148) |
| + hypoxia, aneuploidy (no TMB) | random | 795 | 0.624 | 0.743 | 71% | 76% (148) |
| + hypoxia, aneuploidy (no TMB) | site | 795 | 0.624 | 0.742 | 70% | 76% (148) |
| + TMB | random | 795 | 0.624 | 0.767 | 87% | 91% (148) |
| + TMB | site | 795 | 0.624 | 0.767 | 88% | 90% (148) |

## all pairs (circular removed) — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 336 | 0.610 | 0.506 | 20% | 28% (85) |
| H&E morphology only | site | 336 | 0.610 | 0.501 | 17% | 22% (85) |
| + molecular subtype, MSI | random | 392 | 0.603 | 0.517 | 31% | 52% (94) |
| + molecular subtype, MSI | site | 392 | 0.603 | 0.505 | 29% | 47% (94) |
| + hypoxia, aneuploidy (no TMB) | random | 392 | 0.603 | 0.552 | 43% | 64% (94) |
| + hypoxia, aneuploidy (no TMB) | site | 392 | 0.603 | 0.549 | 41% | 63% (94) |
| + TMB | random | 392 | 0.603 | 0.664 | 75% | 86% (94) |
| + TMB | site | 392 | 0.603 | 0.654 | 75% | 85% (94) |

## image significant (p_adj<0.05)

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 246 | 0.686 | 0.578 | 21% | 36% (73) |
| H&E morphology only | site | 246 | 0.686 | 0.569 | 18% | 32% (73) |
| + molecular subtype, MSI | random | 251 | 0.686 | 0.799 | 72% | 71% (73) |
| + molecular subtype, MSI | site | 251 | 0.686 | 0.800 | 72% | 68% (73) |
| + hypoxia, aneuploidy (no TMB) | random | 251 | 0.686 | 0.813 | 76% | 79% (73) |
| + hypoxia, aneuploidy (no TMB) | site | 251 | 0.686 | 0.816 | 76% | 79% (73) |
| + TMB | random | 251 | 0.686 | 0.826 | 83% | 86% (73) |
| + TMB | site | 251 | 0.686 | 0.826 | 83% | 86% (73) |

## image significant (p_adj<0.05) — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 95 | 0.680 | 0.536 | 14% | 20% (44) |
| H&E morphology only | site | 95 | 0.680 | 0.522 | 13% | 18% (44) |
| + molecular subtype, MSI | random | 100 | 0.684 | 0.582 | 34% | 55% (44) |
| + molecular subtype, MSI | site | 100 | 0.684 | 0.575 | 32% | 50% (44) |
| + hypoxia, aneuploidy (no TMB) | random | 100 | 0.684 | 0.634 | 44% | 68% (44) |
| + hypoxia, aneuploidy (no TMB) | site | 100 | 0.684 | 0.632 | 43% | 68% (44) |
| + TMB | random | 100 | 0.684 | 0.701 | 60% | 80% (44) |
| + TMB | site | 100 | 0.684 | 0.694 | 58% | 80% (44) |

## image significant, non-hypermutator cancers

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 76 | 0.687 | 0.540 | 12% | 18% (34) |
| H&E morphology only | site | 76 | 0.687 | 0.528 | 11% | 15% (34) |
| + molecular subtype, MSI | random | 81 | 0.688 | 0.554 | 25% | 47% (34) |
| + molecular subtype, MSI | site | 81 | 0.688 | 0.544 | 25% | 44% (34) |
| + hypoxia, aneuploidy (no TMB) | random | 81 | 0.688 | 0.572 | 37% | 62% (34) |
| + hypoxia, aneuploidy (no TMB) | site | 81 | 0.688 | 0.559 | 36% | 62% (34) |
| + TMB | random | 81 | 0.688 | 0.697 | 56% | 76% (34) |
| + TMB | site | 81 | 0.688 | 0.687 | 54% | 76% (34) |

## image significant, non-hypermutator cancers — hm-associated removed

| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |
|---|---|---|---|---|---|---|
| H&E morphology only | random | 76 | 0.687 | 0.540 | 12% | 18% (34) |
| H&E morphology only | site | 76 | 0.687 | 0.528 | 11% | 15% (34) |
| + molecular subtype, MSI | random | 81 | 0.688 | 0.554 | 25% | 47% (34) |
| + molecular subtype, MSI | site | 81 | 0.688 | 0.544 | 25% | 44% (34) |
| + hypoxia, aneuploidy (no TMB) | random | 81 | 0.688 | 0.572 | 37% | 62% (34) |
| + hypoxia, aneuploidy (no TMB) | site | 81 | 0.688 | 0.559 | 36% | 62% (34) |
| + TMB | random | 81 | 0.688 | 0.697 | 56% | 76% (34) |
| + TMB | site | 81 | 0.688 | 0.687 | 54% | 76% (34) |
