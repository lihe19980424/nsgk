# public

counts: {'ref': 3200, 'cal': 1600, 'test': 3200}

| method | AUROC | 95% CI | paper AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---|---|---|---|---|
| ms_rank | 0.648 | [0.630, 0.667] | nan | 0.017 | 0.100 |
| ms_vote | 0.624 | [0.604, 0.642] | nan | 0.009 | 0.058 |
| ms_logistic | 0.723 | [0.706, 0.741] | nan | 0.036 | 0.171 |
| nsgk_kernel | 0.674 | [0.657, 0.693] | nan | 0.018 | 0.118 |
| pooled_knn | 0.867 | [0.854, 0.879] | nan | 0.259 | 0.512 |
| pooled_svm | 0.929 | [0.920, 0.938] | nan | 0.383 | 0.646 |
| adjacent | 0.507 | [0.487, 0.527] | nan | 0.016 | 0.037 |
| length_only | 0.741 | [0.724, 0.757] | nan | 0.000 | 0.072 |

## length-matched AUROC

- document: pairs=1281, ms_rank=0.641, ms_vote=0.628, ms_logistic=0.681, nsgk_kernel=0.664, pooled_knn=0.866, pooled_svm=0.926, adjacent=0.535, length_only=0.662
  overlap [8,1664] words, 1585H/1600AI: ms_rank=0.648, ms_vote=0.624, ms_logistic=0.722, nsgk_kernel=0.671, pooled_knn=0.866, pooled_svm=0.930, adjacent=0.509, length_only=0.738
  length-decile stratified: ms_rank=0.655, ms_vote=0.625, ms_logistic=0.713, nsgk_kernel=0.660, pooled_knn=0.862, pooled_svm=0.923, adjacent=0.509, length_only=0.711