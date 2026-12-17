# Request #9 — Dawood et al. (HistBiases) predictions, same tests

## CTransPath_CLAM  (n=918, MUT=295, label agreement 95.1%)

1. PIK3CA AUC: **0.637 (0.599–0.676)** (our MIL on the same patients 0.667; their AUC with their own labels on all 1023: 0.630)
2. Phenotype-only ceiling (PAM50+histology+ER): their folds 0.653, hospital-grouped 0.658; image − ceiling -0.017 (-0.056 to +0.026), p=0.44
3. Within groups: LumA 0.571 (0.514–0.627) (n=424); LumA×ductal 0.621 (0.553–0.685) (n=279); pooled within PAM50×histology **0.578 (0.529–0.628)** (our MIL 0.594)
4. Their PIK3CA score separates: LumA 0.751, ER 0.749, lobular 0.643
5. Phenotype + their score 0.671 vs phenotype only 0.653: Δ **+0.017 (-0.002 to +0.038)**, p=0.07
6. Spearman with our MIL score: 0.660
→ Pre-stated rule (within ≤0.58 and increment upper CI <0.05): **met**

## CTransPath_SGraph  (n=918, MUT=295, label agreement 95.1%)

1. PIK3CA AUC: **0.640 (0.601–0.676)** (our MIL on the same patients 0.667; their AUC with their own labels on all 1023: 0.641)
2. Phenotype-only ceiling (PAM50+histology+ER): their folds 0.653, hospital-grouped 0.658; image − ceiling -0.013 (-0.057 to +0.030), p=0.60
3. Within groups: LumA 0.586 (0.532–0.639) (n=424); LumA×ductal 0.613 (0.546–0.681) (n=279); pooled within PAM50×histology **0.594 (0.544–0.641)** (our MIL 0.594)
4. Their PIK3CA score separates: LumA 0.693, ER 0.651, lobular 0.621
5. Phenotype + their score 0.683 vs phenotype only 0.653: Δ **+0.030 (+0.008 to +0.051)**, p=0.01
6. Spearman with our MIL score: 0.522
→ Pre-stated rule (within ≤0.58 and increment upper CI <0.05): **NOT met**

## SHUFFLE_CLAM  (n=918, MUT=295, label agreement 95.1%)

1. PIK3CA AUC: **0.610 (0.572–0.651)** (our MIL on the same patients 0.667; their AUC with their own labels on all 1023: 0.610)
2. Phenotype-only ceiling (PAM50+histology+ER): their folds 0.653, hospital-grouped 0.658; image − ceiling -0.043 (-0.089 to +0.003), p=0.07
3. Within groups: LumA 0.561 (0.506–0.619) (n=424); LumA×ductal 0.599 (0.532–0.670) (n=279); pooled within PAM50×histology **0.579 (0.528–0.629)** (our MIL 0.594)
4. Their PIK3CA score separates: LumA 0.674, ER 0.630, lobular 0.634
5. Phenotype + their score 0.673 vs phenotype only 0.653: Δ **+0.020 (+0.000 to +0.040)**, p=0.05
6. Spearman with our MIL score: 0.485
→ Pre-stated rule (within ≤0.58 and increment upper CI <0.05): **met**

## SHUFFLE_SGraph  (n=918, MUT=295, label agreement 95.1%)

1. PIK3CA AUC: **0.590 (0.548–0.627)** (our MIL on the same patients 0.667; their AUC with their own labels on all 1023: 0.598)
2. Phenotype-only ceiling (PAM50+histology+ER): their folds 0.649, hospital-grouped 0.658; image − ceiling -0.060 (-0.106 to -0.015), p=0.01
3. Within groups: LumA 0.515 (0.463–0.570) (n=424); LumA×ductal 0.568 (0.500–0.635) (n=279); pooled within PAM50×histology **0.546 (0.497–0.596)** (our MIL 0.594)
4. Their PIK3CA score separates: LumA 0.662, ER 0.628, lobular 0.575
5. Phenotype + their score 0.653 vs phenotype only 0.649: Δ **+0.004 (-0.006 to +0.013)**, p=0.47
6. Spearman with our MIL score: 0.427
→ Pre-stated rule (within ≤0.58 and increment upper CI <0.05): **met**
