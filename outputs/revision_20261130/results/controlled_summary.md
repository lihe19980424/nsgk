# controlled

counts: {'ref': 1920, 'cal': 960, 'test': 1920}

| method | AUROC | 95% CI | paper AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|
| ms_rank | 0.651 | [0.624, 0.680] | nan | 0.036 | 0.147 |
| ms_vote | 0.629 | [0.599, 0.658] | nan | 0.028 | 0.121 |
| ms_logistic | 0.665 | [0.636, 0.695] | nan | 0.026 | 0.148 |
| nsgk_kernel | 0.633 | [0.604, 0.661] | nan | 0.037 | 0.089 |
| pooled_knn | 0.951 | [0.939, 0.960] | nan | 0.000 | 0.570 |
| pooled_svm | 0.982 | [0.976, 0.988] | nan | 0.812 | 0.906 |
| adjacent | 0.612 | [0.583, 0.641] | nan | 0.055 | 0.150 |
| length_only | 0.639 | [0.611, 0.670] | nan | 0.051 | 0.179 |

## length-matched AUROC

- document: pairs=379, ms_rank=0.516, ms_vote=0.504, ms_logistic=0.549, nsgk_kernel=0.505, pooled_knn=0.941, pooled_svm=0.975, adjacent=0.518, length_only=0.500
  overlap [41,551] words, 381H/1420AI: ms_rank=0.570, ms_vote=0.553, ms_logistic=0.583, nsgk_kernel=0.541, pooled_knn=0.946, pooled_svm=0.980, adjacent=0.566, length_only=0.539
  length-decile stratified: ms_rank=0.570, ms_vote=0.524, ms_logistic=0.610, nsgk_kernel=0.539, pooled_knn=0.945, pooled_svm=0.980, adjacent=0.557, length_only=0.545